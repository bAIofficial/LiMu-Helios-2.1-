"""Independent evaluation for a trained Helios from-scratch checkpoint.

Reports real validation/test loss, perplexity and token accuracy on held-out
token shards, plus real generated samples and simple, clearly labelled text
statistics. It does not produce benchmark scores or claims of intelligence.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from helios_lm.checkpoint import CheckpointError, load_checkpoint, verify_checkpoint
from helios_lm.model import HeliosLM
from helios_lm.tokenizer import ByteBPETokenizer, TokenizerError, format_chat_prompt
from helios_lm.train import evaluate_loss, load_token_shard, resolve_amp_dtype, resolve_device

DEFAULT_PROMPTS = [
    "The history of",
    "In 1990, the",
    "Photosynthesis is the process by which",
    "The Roman Republic was",
]
DEFAULT_CHAT_PROMPTS = ["What is photosynthesis?", "Explain what a computer program is in one sentence."]
WORD_RE = re.compile(r"[A-Za-z]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def text_statistics(text: str) -> dict[str, Any]:
    """Deterministic, simple statistics for one generated completion (not an IQ or grammar score)."""
    tokens = text.split()
    bigrams = list(zip(tokens, tokens[1:], strict=False))
    trigrams = list(zip(tokens, tokens[1:], tokens[2:], strict=False))
    unique_bigram_ratio = len(set(bigrams)) / max(1, len(bigrams))
    repeated_trigram_ratio = 1.0 - (len(set(trigrams)) / max(1, len(trigrams)))
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    words = WORD_RE.findall(text)
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "mean_words_per_sentence": round(len(words) / max(1, len(sentences)), 2),
        "unique_bigram_ratio": round(unique_bigram_ratio, 4),
        "repeated_trigram_fraction": round(repeated_trigram_ratio, 4),
        "ends_with_terminal_punctuation": text.rstrip().endswith((".", "!", "?")),
        "lowercase_word_ratio": round(sum(1 for word in words if word.islower()) / max(1, len(words)), 4),
        "note": "surface statistics only; they do not measure truthfulness or reasoning",
    }


def evaluate_checkpoint(
    checkpoint_dir: str | Path,
    *,
    data_dir: str | Path | None = None,
    max_batches: int = 8,
    batch_size: int = 4,
    seq_len: int | None = None,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    seed: int = 1234,
    device: str = "auto",
    prompts: list[str] | None = None,
    max_prompt_tokens: int = 32,
    output: str | Path | None = None,
) -> dict[str, Any]:
    resolved_device = resolve_device(device)
    amp_dtype = resolve_amp_dtype("auto", resolved_device)
    loaded = load_checkpoint(checkpoint_dir, map_location=resolved_device)
    model: HeliosLM = loaded["model"]
    config = loaded["config"]
    tokenizer = ByteBPETokenizer.load(loaded["tokenizer_path"])
    seq = seq_len or min(config.max_seq_len, 128)
    if seq > config.max_seq_len:
        raise ValueError(f"seq_len {seq} exceeds the model context length {config.max_seq_len}.")
    report: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint_dir),
        "integrity": verify_checkpoint(checkpoint_dir),
        "model_config": config.to_dict(),
        "actual_parameters": model.num_parameters,
        "step": loaded["manifest"].get("step"),
        "tokens_seen_during_training": loaded["manifest"].get("tokens_seen"),
        "dataset_version": loaded["manifest"].get("dataset", {}).get("version"),
        "evaluation": {},
        "generations": [],
        "chat_format_generations": [],
    }
    manifest_path = Path(data_dir) / "manifest.json" if data_dir is not None else None
    if manifest_path is not None and data_dir is not None and manifest_path.is_file():
        data_root = Path(data_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for split_name in ("val", "test"):
            split_info = manifest["splits"].get(split_name)
            if not split_info or int(split_info.get("tokens", 0)) < seq + 1:
                continue
            tokens = load_token_shard(data_root / split_info["file"], manifest)
            result = evaluate_loss(
                model,
                tokens,
                batch_size=batch_size,
                seq_len=seq,
                batches=max_batches,
                device=resolved_device,
                amp_dtype=amp_dtype,
            )
            result["split"] = split_name
            result["split_tokens_available"] = int(tokens.size)
            result["dataset_version"] = manifest.get("version")
            report["evaluation"][split_name] = result
    elif manifest_path is not None:
        report["evaluation"]["note"] = f"Dataset manifest not found: {manifest_path}"

    model.eval()
    for prompt in prompts or DEFAULT_PROMPTS:
        prompt_ids = tokenizer.encode(prompt)[-max_prompt_tokens:] or [tokenizer.eos_id]
        tensor = torch.tensor([prompt_ids], dtype=torch.long, device=resolved_device)
        generated = model.generate(
            tensor,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_id,
            seed=seed,
        )
        completion = tokenizer.decode(generated)
        report["generations"].append(
            {
                "prompt": prompt,
                "completion": completion,
                "completion_tokens": len(generated),
                "statistics": text_statistics(completion),
            }
        )
    for prompt in DEFAULT_CHAT_PROMPTS:
        prompt_text = format_chat_prompt(prompt)
        prompt_ids = tokenizer.encode(prompt_text)[-max_prompt_tokens:] or [tokenizer.eos_id]
        tensor = torch.tensor([prompt_ids], dtype=torch.long, device=resolved_device)
        generated = model.generate(
            tensor,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tokenizer.eos_id,
            seed=seed,
        )
        completion = tokenizer.decode(generated)
        report["chat_format_generations"].append(
            {
                "prompt": prompt,
                "completion": completion,
                "completion_tokens": len(generated),
                "statistics": text_statistics(completion),
            }
        )
    generations = report["generations"] + report["chat_format_generations"]
    if generations:
        report["generation_summary"] = {
            "samples": len(generations),
            "mean_words": round(sum(item["statistics"]["words"] for item in generations) / len(generations), 2),
            "mean_unique_bigram_ratio": round(
                sum(item["statistics"]["unique_bigram_ratio"] for item in generations) / len(generations), 4
            ),
            "mean_repeated_trigram_fraction": round(
                sum(item["statistics"]["repeated_trigram_fraction"] for item in generations) / len(generations), 4
            ),
            "samples_ending_with_punctuation": sum(
                1 for item in generations if item["statistics"]["ends_with_terminal_punctuation"]
            ),
            "sampling": {
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "max_new_tokens": max_new_tokens,
                "seed": seed,
            },
            "warning": "All samples are shown, not cherry-picked. Surface statistics are not a quality score.",
        }
    report["status"] = "evaluated"
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(target)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained Helios checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data/helios/processed/helios-en-v1")
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        report = evaluate_checkpoint(
            args.checkpoint,
            data_dir=args.data_dir if args.data_dir else None,
            max_batches=args.max_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            device=args.device,
            output=args.output,
        )
    except (CheckpointError, TokenizerError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    print(
        f"Checkpoint: {report['checkpoint']} (step {report['step']}, parameters {report['actual_parameters']:,})\n"
        f"Integrity: {'valid' if report['integrity']['valid'] else 'INVALID'}"
    )
    for split, metrics in report["evaluation"].items():
        if not isinstance(metrics, dict):
            continue
        if "val_loss" in metrics:
            print(
                f"{split}: loss={metrics['val_loss']:.4f} perplexity={metrics['perplexity']:.2f} "
                f"token_accuracy={metrics['token_accuracy']:.3f}"
            )
    for item in report["generations"]:
        print(f"\nPrompt: {item['prompt']!r}\nGeneration: {item['completion']!r}")
        stats = item["statistics"]
        print(
            f"  words={stats['words']} sentences={stats['sentences']} "
            f"unique_bigram_ratio={stats['unique_bigram_ratio']} "
            f"repeated_trigram_fraction={stats['repeated_trigram_fraction']}"
        )
    for item in report["chat_format_generations"]:
        print(f"\nChat prompt: {item['prompt']!r}\nGeneration: {item['completion']!r}")
    if report.get("report_path"):
        print(f"\nReport saved: {report['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
