"""Unit tests for dataset preparation, tokenization and fine-tuning configuration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.clean_dataset import CleanReport, DatasetError, clean_records, normalize_record, read_jsonl
from training.finetune import DEFAULT_CONFIG_PATH, ChatDataCollator, TrainingError, load_training_config
from training.prepare_dataset import prepare_dataset
from training.tokenize import length_statistics, tokenize_file, tokenize_messages, tokenize_records


class FakeTokenizer:
    """Minimal tokenizer double with no chat template."""

    chat_template = None

    def __call__(self, text: str, truncation: bool = True, max_length: int = 128, add_special_tokens: bool = False):
        del add_special_tokens
        ids = [(sum(ord(char) for char in word) % 200) + 1 for word in text.split()]
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": ids}


def test_normalize_record_accepts_supported_formats() -> None:
    messages = normalize_record(
        {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    )
    assert messages is not None and len(messages) == 2
    instruction = normalize_record({"instruction": "Add numbers", "input": "2 and 3", "output": "5"})
    assert instruction == [
        {"role": "user", "content": "Add numbers\n\n2 and 3"},
        {"role": "assistant", "content": "5"},
    ]
    assert normalize_record({"prompt": "P", "response": "R"}) is not None
    assert normalize_record({"user": "U", "assistant": "A"}) is not None
    assert normalize_record({"messages": [{"role": "user", "content": "only user"}]}) is None
    assert (
        normalize_record({"messages": [{"role": "assistant", "content": "first"}, {"role": "user", "content": "x"}]})
        is None
    )
    assert (
        normalize_record({"messages": [{"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}]})
        is None
    )
    assert normalize_record("not a mapping") is None
    assert normalize_record({"instruction": "x", "output": 3}) is None


def test_clean_records_counts_and_deduplicates() -> None:
    records = [
        {
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A sufficiently long answer."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A sufficiently long answer."},
            ]
        },
        {"messages": [{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "Tiny"}]},
        {"bad": "record"},
    ]
    cleaned, report = clean_records(records, min_chars=10, max_chars=1000)
    assert isinstance(report, CleanReport)
    assert report.total_records == 4
    assert report.kept == 1
    assert report.duplicates == 1
    assert report.too_short == 1
    assert report.invalid == 1
    assert len(cleaned) == 1
    assert cleaned[0]["messages"][1]["content"] == "A sufficiently long answer."
    assert "record 4" in report.errors[0]


def test_prepare_dataset_is_deterministic_and_writes_manifest(tmp_path: Path) -> None:
    records = [
        {
            "messages": [
                {"role": "user", "content": f"Question number {index}"},
                {"role": "assistant", "content": f"Answer number {index} is here."},
            ]
        }
        for index in range(10)
    ]
    raw = tmp_path / "raw.jsonl"
    raw.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    first = prepare_dataset(raw, tmp_path / "out1", validation_ratio=0.2, seed=7)
    prepare_dataset(raw, tmp_path / "out2", validation_ratio=0.2, seed=7)
    assert first["train_examples"] == 8
    assert first["validation_examples"] == 2
    assert (tmp_path / "out1" / "train.jsonl").read_text(encoding="utf-8") == (
        tmp_path / "out2" / "train.jsonl"
    ).read_text(encoding="utf-8")
    assert (tmp_path / "out1" / "dataset_manifest.json").is_file()
    assert len(read_jsonl(tmp_path / "out1" / "validation.jsonl")) == 2
    single = tmp_path / "single.jsonl"
    single.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
    manifest = prepare_dataset(single, tmp_path / "out3", validation_ratio=0.2)
    assert manifest["train_examples"] == 1 and manifest["validation_examples"] == 0
    with pytest.raises(DatasetError):
        prepare_dataset(raw, tmp_path / "out4", validation_ratio=1.0)


def test_tokenization_and_length_statistics(tmp_path: Path) -> None:
    tokenizer = FakeTokenizer()
    messages = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "General Kenobi"}]
    encoded = tokenize_messages(messages, tokenizer, max_length=50)
    assert len(encoded["input_ids"]) == len(encoded["attention_mask"]) == len(encoded["labels"])
    assert encoded["input_ids"] == encoded["labels"]
    assert set(encoded["attention_mask"]) == {1}
    short = tokenize_messages(messages, tokenizer, max_length=2)
    assert len(short["input_ids"]) == 2
    records = [
        {"messages": messages},
        {
            "messages": [
                {"role": "user", "content": "Another question with more words"},
                {"role": "assistant", "content": "Another answer"},
            ]
        },
    ]
    tokenized = tokenize_records(records, tokenizer, max_length=50)
    stats = length_statistics(tokenized)
    assert stats["count"] == 2
    assert stats["min"] == len(encoded["input_ids"])
    assert stats["max"] > stats["min"]
    raw = tmp_path / "data.jsonl"
    raw.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    result = tokenize_file(raw, "fake-model", 50, tokenizer=tokenizer)
    assert result["records"] == 2
    assert result["tokens"]["count"] == 2


def test_chat_data_collator_pads_correctly() -> None:
    torch = pytest.importorskip("torch")
    collator = ChatDataCollator(pad_token_id=0, torch_module=torch)
    batch = collator(
        [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [4, 5]},
        ]
    )
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"].tolist() == [[1, 2, 3], [4, 5, -100]]
    assert batch["input_ids"].dtype == torch.long


def test_training_config_defaults_and_validation(tmp_path: Path) -> None:
    config = load_training_config(DEFAULT_CONFIG_PATH)
    assert config["method"] == "lora"
    assert config["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config["max_seq_length"] == 512
    assert Path(config["train_file"]).is_absolute()
    assert Path(config["output_dir"]).is_absolute()
    assert "q_proj" in config["target_modules"]
    overridden = load_training_config(DEFAULT_CONFIG_PATH, {"max_steps": 3, "method": "qlora", "precision": "fp32"})
    assert overridden["max_steps"] == 3 and overridden["method"] == "qlora" and overridden["precision"] == "fp32"
    with pytest.raises(TrainingError, match="method"):
        load_training_config(DEFAULT_CONFIG_PATH, {"method": "pretrain"})
    with pytest.raises(TrainingError, match="precision"):
        load_training_config(DEFAULT_CONFIG_PATH, {"precision": "int4"})
    with pytest.raises(TrainingError, match="max_seq_length"):
        load_training_config(DEFAULT_CONFIG_PATH, {"max_seq_length": 4})
    with pytest.raises(TrainingError, match="not found"):
        load_training_config(tmp_path / "missing.yaml")


def test_qlora_is_rejected_cleanly_without_supported_hardware(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from training.finetune import run_finetune

    if torch.cuda.is_available():
        pytest.skip("This test checks the clear error path on systems without CUDA")
    with pytest.raises(TrainingError, match="QLoRA needs an NVIDIA CUDA GPU|Training dependencies are missing"):
        run_finetune(
            DEFAULT_CONFIG_PATH,
            {
                "method": "qlora",
                "base_model": "hf-internal-testing/tiny-random-LlamaForCausalLM",
                "output_dir": tmp_path / "out",
                "max_steps": 1,
            },
        )
