"""Tests for the from-scratch LiMu Helios model stack (architecture, tokenizer, data, training)."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from core.configuration import PROJECT_ROOT, ConfigError, load_config
from core.engine import HeliosEngine
from core.helios_backend import HeliosBackend, fit_chat_prompt, format_chat_messages
from helios_lm.checkpoint import load_checkpoint, save_checkpoint, verify_checkpoint
from helios_lm.config import ModelConfig, get_config
from helios_lm.model import HeliosLM, verify_parameters
from helios_lm.tokenizer import ByteBPETokenizer, format_chat_example, format_chat_prompt
from helios_lm.train import train
from tests.conftest import fake_hardware, make_test_config


def tiny_config() -> ModelConfig:
    return ModelConfig(
        name="tiny-test",
        description="Small architecture for unit tests.",
        vocab_size=300,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
    )


def _tiny_tokenizer(path: Path) -> Path:
    tokenizer = ByteBPETokenizer()
    tokenizer.train("The quick brown fox jumps over the lazy dog. " * 40, 330)
    tokenizer.save(path)
    return path


def _save_tiny_checkpoint(tmp_path: Path) -> tuple[Path, Path, ModelConfig]:
    config = tiny_config()
    tokenizer_path = _tiny_tokenizer(tmp_path / "tokenizer.json")
    torch.manual_seed(7)
    model = HeliosLM(config)
    checkpoint_dir = tmp_path / "checkpoint"
    save_checkpoint(
        checkpoint_dir,
        model=model,
        config=config,
        tokenizer_path=tokenizer_path,
        step=1,
        tokens_seen=32,
    )
    return checkpoint_dir, tokenizer_path, config


def test_all_presets_match_real_parameter_counts_and_final_reaches_target() -> None:
    for name in ("prototype", "100m", "300m", "500m", "1b", "final"):
        result = verify_parameters(get_config(name))
        assert result["match"] is True, name
        assert result["configured_estimate"] == result["instantiated_meta_parameters"]
    final = verify_parameters(get_config("final"))
    assert 1_500_000_000 <= final["instantiated_meta_parameters"] <= 2_000_000_000
    assert final["in_final_target_range"] is True
    assert final["instantiated_meta_parameters"] == 1_677_854_720


def test_prototype_real_model_summary_matches_estimate() -> None:
    config = get_config("prototype")
    torch.manual_seed(0)
    model = HeliosLM(config)
    summary = model.summary()
    assert summary["actual_parameters"] == config.estimate_parameters() == 1_721_664
    assert summary["trainable_parameters"] == summary["actual_parameters"]
    assert summary["frozen_parameters"] == 0
    assert summary["breakdown_sum"] == summary["actual_parameters"]
    assert summary["breakdown"]["token_embedding"] == 2048 * 192


def test_helios_runtime_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = load_config(PROJECT_ROOT / "config" / "config.yaml", root=PROJECT_ROOT, use_env=False)
    assert config.helios.runtime == "helios"
    assert config.helios.device == "auto"
    monkeypatch.setenv("HELIOS_RUNTIME", "llama")
    overridden = load_config(PROJECT_ROOT / "config" / "config.yaml", root=PROJECT_ROOT, use_env=False)
    assert overridden.helios.runtime == "llama"
    monkeypatch.delenv("HELIOS_RUNTIME")
    text = (PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("  runtime: helios", "  runtime: quantum", 1), encoding="utf-8")
    with pytest.raises(ConfigError, match="helios.runtime"):
        load_config(bad, root=PROJECT_ROOT, use_env=False)


def test_tokenizer_training_roundtrip_and_specials(tmp_path: Path) -> None:
    tokenizer = ByteBPETokenizer()
    corpus = "The quick brown fox jumps over the lazy dog. " * 60 + "Photosynthesis makes oxygen. " * 30
    result = tokenizer.train(corpus, 330)
    assert 260 <= result.vocab_size <= 330
    assert result.merges == result.vocab_size - 260
    sample = "The quick brown fox jumps over the lazy dog! Café."
    ids = tokenizer.encode(sample)
    assert tokenizer.decode(ids) == sample
    assert len(ids) < len(sample.encode("utf-8"))
    chat = format_chat_prompt("What is a fox?")
    assert chat.startswith("<|user|>") and chat.endswith("<|assistant|>")
    chat_ids = tokenizer.encode(chat)
    assert tokenizer.user_id in chat_ids and tokenizer.assistant_id in chat_ids
    example = format_chat_example("Hi", "Hello there")
    assert example.endswith("<|endoftext|>")
    path = tokenizer.save(tmp_path / "tok.json")
    loaded = ByteBPETokenizer.load(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode(sample) == ids
    assert loaded.decode(ids) == sample


def test_model_forward_backward_and_attention_cache_equivalence() -> None:
    config = tiny_config()
    torch.manual_seed(11)
    model = HeliosLM(config)
    assert model.num_parameters == config.estimate_parameters()
    inputs = torch.randint(0, config.vocab_size, (2, 20))
    logits, loss, _ = model(inputs, targets=inputs)
    assert logits.shape == (2, 20, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [param.detach().clone() for param in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    changed = sum(1 for old, new in zip(before, model.parameters(), strict=True) if not torch.equal(old, new.detach()))
    assert changed > 0

    model.eval()
    prompt = torch.tensor([[5, 6, 7, 8, 9]])
    with torch.no_grad():
        full_logits, _, _ = model(prompt)
        _, _, past = model(prompt, use_cache=True)
        next_token = int(full_logits[0, -1].argmax().item())
        incremental, _, _ = model(torch.tensor([[next_token]]), past_kv=past, use_cache=True)
        recomputed, _, _ = model(torch.cat([prompt, torch.tensor([[next_token]])], dim=1))
    assert torch.allclose(incremental[0, 0], recomputed[0, -1], atol=1e-4)
    generated = model.generate(prompt, 4, temperature=0, top_k=5)
    assert len(generated) <= 4
    assert generated[0] == next_token


def test_checkpoint_integrity_and_load_detects_tampering(tmp_path: Path) -> None:
    checkpoint_dir, _, config = _save_tiny_checkpoint(tmp_path)
    verification = verify_checkpoint(checkpoint_dir)
    assert verification["valid"] is True
    assert verification["actual_parameters"] == config.estimate_parameters()
    loaded = load_checkpoint(checkpoint_dir)
    assert loaded["config"].to_dict() == config.to_dict()
    assert loaded["training_state"]["step"] == 1
    with (checkpoint_dir / "model.pt").open("ab") as handle:
        handle.write(b"tamper")
    broken = verify_checkpoint(checkpoint_dir)
    assert broken["valid"] is False
    assert any("model.pt" in problem for problem in broken["problems"])


def test_real_training_loop_saves_checkpoints_and_resumes(tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    for split, length in (("train", 6000), ("val", 1500), ("test", 800)):
        array = rng.integers(0, 2048, size=length, dtype=np.uint16)
        (data_dir / f"{split}.bin").write_bytes(array.tobytes())
    manifest = {
        "version": "unit-test-v1",
        "dtype": "uint16",
        "tokenizer": {"sha256": "test"},
        "source_ids": ["unit-test"],
        "splits": {
            split: {"file": f"{split}.bin", "documents": 1, "tokens": length}
            for split, length in (("train", 6000), ("val", 1500), ("test", 800))
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run_dir = tmp_path / "run"
    tokenizer_path = _tiny_tokenizer(tmp_path / "tok.json")

    def args(max_steps: int, resume: str) -> Namespace:
        return Namespace(
            config="prototype",
            data_dir=str(data_dir),
            run_dir=str(run_dir),
            tokenizer=str(tokenizer_path),
            seq_len=16,
            batch_size=2,
            grad_accum=1,
            max_steps=max_steps,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=1,
            weight_decay=0.01,
            grad_clip=1.0,
            eval_interval=2,
            eval_batches=1,
            save_interval=1,
            log_interval=1,
            seed=7,
            device="cpu",
            dtype="float32",
            gradient_checkpointing=False,
            resume=resume,
            init_from=None,
            sample_every=0,
            prompt="The history of",
        )

    first = train(args(2, "off"))
    assert first["status"] == "training_complete_for_this_run"
    assert first["actual_parameters"] == 1_721_664
    assert first["steps_completed"] == 2
    assert first["tokens_processed"] == 2 * 2 * 16
    assert first["final_train_loss"] is not None and np.isfinite(first["final_train_loss"])
    assert first["last_eval"] is not None and first["last_eval"]["val_loss"] > 0
    assert "perplexity" in first["last_eval"]
    assert (run_dir / "checkpoints" / "step-000001" / "manifest.json").is_file()
    assert (run_dir / "checkpoints" / "step-000002" / "manifest.json").is_file()

    resumed = train(args(3, "auto"))
    assert resumed["resumed_from"] is not None
    assert resumed["steps_completed"] == 3
    assert resumed["steps_this_run"] == 1
    assert resumed["tokens_processed"] == 3 * 2 * 16
    assert (run_dir / "checkpoints" / "step-000003" / "model.pt").is_file()
    logs = (run_dir / "train_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(logs) >= 3
    record = json.loads(logs[0])
    assert set(("step", "loss", "lr", "tokens_seen", "tokens_per_second")) <= set(record)


def test_helios_backend_and_engine_runtime(tmp_path: Path) -> None:
    checkpoint_dir, tokenizer_path, _ = _save_tiny_checkpoint(tmp_path)
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    fitted = fit_chat_prompt(
        tokenizer,
        [{"role": "system", "content": "Instructions: " * 80}, {"role": "user", "content": "What is a fox?"}],
        budget=10,
    )
    assert len(fitted) <= 10
    assert fitted[0] == tokenizer.user_id and fitted[-1] == tokenizer.assistant_id
    backend = HeliosBackend(
        checkpoint=checkpoint_dir,
        tokenizer=tokenizer_path,
        device="cpu",
        max_new_tokens=8,
    )
    backend.load()
    assert backend.loaded is True
    info = backend.info()
    assert info.loaded is True and info.backend == "cpu"
    assert "helios_lm" in str(info.executable)
    prompt = format_chat_messages([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}])
    assert prompt.endswith("<|assistant|>") and "<|user|>Hello" in prompt
    params = {"max_tokens": 6, "temperature": 0.8, "top_k": 20, "top_p": 0.95, "repeat_penalty": 1.0, "seed": 3}
    chunks = list(backend.chat_stream([{"role": "user", "content": "Hello"}], params))
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert 1 <= backend.last_metrics.completion_tokens <= 6
    assert backend.last_metrics.prompt_tokens > 0
    backend.unload()
    assert backend.loaded is False

    config = make_test_config(tmp_path)
    config.helios.runtime = "helios"
    config.helios.checkpoint = str(checkpoint_dir)
    config.helios.tokenizer = str(tokenizer_path)
    config.helios.device = "cpu"
    config.generation.max_tokens = 5
    engine = HeliosEngine(config, hardware=fake_hardware())
    try:
        assert engine.load_model() is True
        assert engine.model_loaded is True
        assert engine.current_model_id == "helios-from-scratch"
        assert engine.backend is not None and engine.backend.info().context_length == 32
    finally:
        engine.close()

    bad_config = make_test_config(tmp_path / "second")
    bad_config.helios.runtime = "helios"
    bad_config.helios.checkpoint = str(tmp_path / "missing-checkpoint")
    bad_engine = HeliosEngine(bad_config, hardware=fake_hardware())
    try:
        assert bad_engine.load_model() is False
        assert bad_engine.model_error is not None and "checkpoint not found" in bad_engine.model_error
    finally:
        bad_engine.close()
