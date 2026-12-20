"""Genuine pretraining / instruction-tuning loop for the Helios from-scratch model.

Every loss, perplexity, token count, throughput and checkpoint comes from real
computation on this computer. No progress is simulated.

Usage:
    python -m helios_lm.train --config prototype --data-dir data/helios/processed/helios-en-v1 \
        --tokenizer models/helios/tokenizer.json --run-dir models/helios/runs/prototype
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from helios_lm.checkpoint import load_checkpoint, save_checkpoint
from helios_lm.config import get_config
from helios_lm.model import HeliosLM


class TrainingError(RuntimeError):
    """Raised when training cannot start or continue."""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def learning_rate_at(step: int, *, base_lr: float, min_lr: float, warmup_steps: int, max_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = max(0.0, min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def load_token_shard(path: Path, manifest: dict[str, Any]) -> np.ndarray:
    dtype_name = manifest.get("dtype", "uint16")
    dtype = np.uint16 if dtype_name == "uint16" else np.uint32
    array = np.memmap(path, dtype=dtype, mode="r")
    if array.size < 2:
        raise TrainingError(f"Token file {path} is empty or too small.")
    return array


def sample_batch(
    tokens: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    generator: np.random.Generator,
    fixed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    length = int(tokens.size)
    if length < seq_len + 1:
        raise TrainingError(f"Token shard has {length} tokens, need at least {seq_len + 1}.")
    max_start = length - seq_len - 1
    if fixed:
        starts = [min(max_start, int(i * length / max(1, batch_size))) for i in range(batch_size)]
    else:
        starts = generator.integers(0, max_start, size=batch_size).tolist()
    inputs = np.stack([np.asarray(tokens[start : start + seq_len], dtype=np.int64) for start in starts])
    targets = np.stack([np.asarray(tokens[start + 1 : start + seq_len + 1], dtype=np.int64) for start in starts])
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise TrainingError("CUDA was requested but this PyTorch build has no CUDA support. Use --device cpu.")
    return device


def resolve_amp_dtype(requested: str, device: torch.device) -> torch.dtype | None:
    if requested == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return None
    if requested == "float32":
        return None
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    raise TrainingError(f"Unknown dtype '{requested}'.")


@torch.no_grad()
def evaluate_loss(
    model: HeliosLM,
    tokens: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    batches: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    correct = 0
    total = 0
    generator = np.random.default_rng(20240001)
    for _ in range(batches):
        inputs, targets = sample_batch(tokens, batch_size=batch_size, seq_len=seq_len, generator=generator, fixed=True)
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, loss, _ = model(inputs, targets=targets)
        if loss is None:
            raise TrainingError("Evaluation produced no loss.")
        losses.append(float(loss.item()))
        predictions = logits.argmax(dim=-1)
        correct += int((predictions == targets).sum().item())
        total += int(targets.numel())
    mean_loss = sum(losses) / max(1, len(losses))
    perplexity = math.exp(mean_loss) if mean_loss < 50 else float("inf")
    return {
        "val_loss": mean_loss,
        "perplexity": perplexity,
        "token_accuracy": correct / max(1, total),
        "batches": len(losses),
        "tokens": total,
    }


def find_latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints_dir = run_dir / "checkpoints"
    if not checkpoints_dir.is_dir():
        return None
    candidates = sorted(path for path in checkpoints_dir.iterdir() if (path / "manifest.json").is_file())
    return candidates[-1] if candidates else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Helios from-scratch language model.")
    parser.add_argument("--config", default="prototype", help="Model preset: prototype, 100m, 300m, 500m, 1b, final.")
    parser.add_argument("--data-dir", default="data/helios/processed/helios-en-v1", help="Directory with token shards.")
    parser.add_argument("--run-dir", default=None, help="Output directory for config, logs and checkpoints.")
    parser.add_argument("--tokenizer", default="models/helios/tokenizer.json", help="Helios tokenizer JSON.")
    parser.add_argument(
        "--seq-len", type=int, default=None, help="Sequence length (default: model max_seq_len, capped)."
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", default="auto", help="auto | off | path to a checkpoint directory.")
    parser.add_argument("--init-from", default=None, help="Optional checkpoint directory for weight transfer.")
    parser.add_argument(
        "--sample-every", type=int, default=100, help="Write a generated sample every N steps (0 = off)."
    )
    parser.add_argument("--prompt", default="The history of", help="Prompt used for periodic samples.")
    return parser


def train(args: argparse.Namespace) -> dict[str, Any]:
    config = get_config(args.config)
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(args.dtype, device)
    seq_len = args.seq_len or config.max_seq_len
    if seq_len > config.max_seq_len:
        raise TrainingError(f"--seq-len {seq_len} is larger than the model context length {config.max_seq_len}.")
    if seq_len < 8:
        raise TrainingError("--seq-len must be at least 8.")
    if args.batch_size < 1 or args.grad_accum < 1 or args.max_steps < 1:
        raise TrainingError("batch size, gradient accumulation and max steps must be positive.")

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise TrainingError(f"Dataset manifest not found: {manifest_path}. Run the data pipeline first.")
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_tokens = load_token_shard(data_dir / dataset_manifest["splits"]["train"]["file"], dataset_manifest)
    val_info = dataset_manifest["splits"].get("val") or dataset_manifest["splits"].get("validation")
    if not val_info or int(val_info.get("tokens", 0)) < seq_len + 1:
        raise TrainingError("Validation split is missing or too small for the chosen sequence length.")
    val_tokens = load_token_shard(data_dir / val_info["file"], dataset_manifest)

    run_dir = Path(args.run_dir or f"models/helios/runs/{config.name}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"
    eval_log_path = run_dir / "eval_log.jsonl"

    model = HeliosLM(config).to(device)
    if model.num_parameters != config.estimate_parameters():
        raise TrainingError(
            f"Parameter count mismatch: instantiated {model.num_parameters} vs estimate {config.estimate_parameters()}."
        )
    model.gradient_checkpointing = bool(args.gradient_checkpointing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, eps=1e-8
    )

    step = 0
    tokens_seen = 0
    resumed_from: str | None = None
    initialized_from: str | None = None
    resume_target: Path | None = None
    if args.resume not in {"auto", "off"}:
        resume_target = Path(args.resume)
    elif args.resume == "auto":
        resume_target = find_latest_checkpoint(run_dir)
    if resume_target is not None:
        checkpoint = load_checkpoint(resume_target, map_location=device)
        if checkpoint["config"].to_dict() != config.to_dict():
            raise TrainingError("Checkpoint architecture does not match the requested --config preset.")
        model.load_state_dict(checkpoint["model"].state_dict())
        state = checkpoint["training_state"]
        step = int(state.get("step", checkpoint["manifest"].get("step", 0)))
        tokens_seen = int(state.get("tokens_seen", checkpoint["manifest"].get("tokens_seen", 0)))
        if checkpoint["optimizer_state"] is not None:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state"]["optimizer"])
            except (ValueError, KeyError) as exc:
                raise TrainingError(f"Optimizer state could not be restored: {exc}") from exc
        if isinstance(state.get("torch_rng_state"), torch.Tensor):
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        resumed_from = str(resume_target)
    elif args.init_from:
        checkpoint = load_checkpoint(args.init_from, map_location=device)
        if checkpoint["config"].to_dict() != config.to_dict():
            raise TrainingError("--init-from checkpoint architecture does not match --config.")
        model.load_state_dict(checkpoint["model"].state_dict())
        initialized_from = args.init_from

    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed + step * 100003)
    run_config = {
        "created_at": now_iso(),
        "status": "training",
        "args": vars(args),
        "model_config": config.to_dict(),
        "actual_parameters": model.num_parameters,
        "parameter_breakdown": model.parameter_breakdown(),
        "dataset": {
            "version": dataset_manifest.get("version"),
            "tokenizer_sha256": dataset_manifest.get("tokenizer", {}).get("sha256"),
            "train_tokens": int(train_tokens.size),
            "val_tokens": int(val_tokens.size),
            "sources": dataset_manifest.get("source_ids"),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
            "cpu_count": os.cpu_count(),
            "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 1),
            "resumed_from": resumed_from,
            "initialized_from": initialized_from,
        },
    }
    config_file = run_dir / "run_config.json"
    if not config_file.exists():
        config_file.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    resume_file = run_dir / "last_resume.json"
    resume_file.write_text(
        json.dumps(
            {"time": now_iso(), "resumed_from": resumed_from, "initialized_from": initialized_from, "step": step}
        ),
        encoding="utf-8",
    )

    start_time = time.perf_counter()
    steps_this_run = 0
    last_loss: float | None = None
    last_grad_norm: float | None = None
    last_eval: dict[str, Any] | None = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16 and device.type == "cuda")
    tokenizer = None
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        tokenizer_path = Path(resume_target) / "tokenizer.json" if resume_target else tokenizer_path
    print(
        f"Helios {config.name}: actual_parameters={model.num_parameters:,} device={device} seq_len={seq_len} "
        f"batch={args.batch_size} grad_accum={args.grad_accum} start_step={step} max_steps={args.max_steps}",
        flush=True,
    )
    if tokenizer_path.is_file():
        from helios_lm.tokenizer import ByteBPETokenizer

        tokenizer = ByteBPETokenizer.load(tokenizer_path)

    def write_log(record: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run_eval(current_step: int) -> dict[str, Any]:
        result = evaluate_loss(
            model,
            val_tokens,
            batch_size=args.batch_size,
            seq_len=seq_len,
            batches=args.eval_batches,
            device=device,
            amp_dtype=amp_dtype,
        )
        record = {"time": now_iso(), "step": current_step, "tokens_seen": tokens_seen, **result}
        with eval_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"  eval step {current_step}: val_loss={result['val_loss']:.4f} perplexity={result['perplexity']:.2f} "
            f"token_acc={result['token_accuracy']:.3f}",
            flush=True,
        )
        return result

    model.train()
    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        loss_value: float | None = None
        for _ in range(args.grad_accum):
            inputs, targets = sample_batch(
                train_tokens, batch_size=args.batch_size, seq_len=seq_len, generator=generator
            )
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, loss, _ = model(inputs, targets=targets)
                if loss is None:
                    raise TrainingError("Training step produced no loss.")
                scaled_loss = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accumulated_loss += float(loss.item())
            loss_value = accumulated_loss / args.grad_accum

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        lr = learning_rate_at(
            step, base_lr=args.lr, min_lr=args.min_lr, warmup_steps=args.warmup_steps, max_steps=args.max_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        step += 1
        steps_this_run += 1
        tokens_seen += args.batch_size * args.grad_accum * seq_len
        last_loss = loss_value
        last_grad_norm = grad_norm

        if step % args.log_interval == 0 or step == 1:
            elapsed = time.perf_counter() - start_time
            throughput = (steps_this_run * args.batch_size * args.grad_accum * seq_len) / max(elapsed, 1e-6)
            gpu_memory_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
            )
            record = {
                "time": now_iso(),
                "step": step,
                "loss": loss_value,
                "grad_norm": grad_norm,
                "lr": lr,
                "tokens_seen": tokens_seen,
                "tokens_per_second": throughput,
                "elapsed_seconds": round(elapsed, 2),
                "gpu_memory_peak_mb": gpu_memory_mb,
            }
            write_log(record)
            print(
                f"step {step}/{args.max_steps} loss={loss_value:.4f} grad_norm={grad_norm:.3f} lr={lr:.2e} "
                f"tokens={tokens_seen:,} tok/s={throughput:.0f} elapsed={elapsed:.1f}s",
                flush=True,
            )

        if tokenizer is not None and args.sample_every > 0 and (step % args.sample_every == 0 or step == 1):
            model.eval()
            prompt_ids = tokenizer.encode(args.prompt) or [tokenizer.eos_id]
            with torch.no_grad():
                generated = model.generate(
                    torch.tensor([prompt_ids], dtype=torch.long, device=device),
                    max_new_tokens=48,
                    temperature=0.8,
                    top_k=40,
                    seed=args.seed + step,
                )
            print(f"  sample step {step}: {tokenizer.decode(generated)!r}", flush=True)
            with (run_dir / "samples.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "time": now_iso(),
                            "step": step,
                            "prompt": args.prompt,
                            "completion": tokenizer.decode(generated),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            model.train()

        if step % args.eval_interval == 0 or step == args.max_steps:
            last_eval = run_eval(step)

        if step % args.save_interval == 0 or step == args.max_steps:
            save_checkpoint(
                run_dir / "checkpoints" / f"step-{step:06d}",
                model=model,
                config=config,
                tokenizer_path=tokenizer_path,
                step=step,
                tokens_seen=tokens_seen,
                optimizer=optimizer,
                training_args=vars(args),
                dataset_manifest=dataset_manifest,
                extra={"loss": loss_value, "eval": last_eval, "resumed_from": resumed_from},
            )

    elapsed = time.perf_counter() - start_time
    summary = {
        "status": "training_complete_for_this_run",
        "model_preset": config.name,
        "actual_parameters": model.num_parameters,
        "trainable_parameters": model.num_trainable_parameters,
        "frozen_parameters": model.num_frozen_parameters,
        "steps_completed": step,
        "steps_this_run": steps_this_run,
        "tokens_processed": tokens_seen,
        "tokens_per_second_this_run": (
            steps_this_run * args.batch_size * args.grad_accum * seq_len / max(elapsed, 1e-6)
        ),
        "final_train_loss": last_loss,
        "last_grad_norm": last_grad_norm,
        "last_eval": last_eval,
        "elapsed_seconds_this_run": round(elapsed, 2),
        "device": str(device),
        "dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "gpu_memory_peak_mb": (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if device.type == "cuda" else None
        ),
        "dataset": run_config["dataset"],
        "checkpoints_dir": str(run_dir / "checkpoints"),
        "resumed_from": resumed_from,
        "finished_at": now_iso(),
    }
    (run_dir / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        train(args)
    except (TrainingError, OSError, ValueError) as exc:
        print(f"Training error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
