"""Generate English text with a trained Helios from-scratch checkpoint.

Usage:
    python -m helios_lm.generate --checkpoint models/helios/runs/prototype/checkpoints/step-000200 \
        --prompt "The history of" --max-new-tokens 80
    python -m helios_lm.generate --checkpoint <dir> --chat "What is photosynthesis?"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from helios_lm.checkpoint import CheckpointError, load_checkpoint
from helios_lm.tokenizer import ByteBPETokenizer, TokenizerError, format_chat_prompt


def build_prompt_ids(tokenizer: ByteBPETokenizer, prompt: str, *, chat: bool) -> list[int]:
    text = format_chat_prompt(prompt) if chat else prompt
    ids = tokenizer.encode(text)
    if not ids:
        ids = [tokenizer.eos_id]
    return ids


def generate_text(
    checkpoint_dir: str | Path,
    prompt: str,
    *,
    chat: bool = False,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    loaded = load_checkpoint(checkpoint_dir, map_location=device)
    model = loaded["model"]
    tokenizer = ByteBPETokenizer.load(loaded["tokenizer_path"])
    prompt_ids = build_prompt_ids(tokenizer, prompt, chat=chat)
    tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    started = time.perf_counter()
    generated: list[int] = []
    first_token_seconds: float | None = None
    for token_id in model.stream_generate(
        tensor,
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_id,
        seed=seed,
    ):
        if first_token_seconds is None:
            first_token_seconds = time.perf_counter() - started
        generated.append(token_id)
    elapsed = time.perf_counter() - started
    completion = tokenizer.decode(generated)
    return {
        "checkpoint": str(checkpoint_dir),
        "prompt": prompt,
        "chat_format": chat,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(generated),
        "completion": completion,
        "seconds": round(elapsed, 3),
        "tokens_per_second": len(generated) / max(elapsed, 1e-6),
        "first_token_seconds": round(first_token_seconds, 3) if first_token_seconds is not None else None,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "seed": seed,
        "model": loaded["manifest"]["model_config"]["name"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate text with a trained Helios model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="The history of")
    parser.add_argument("--chat", action="store_true", help="Wrap the prompt in the Helios User/Assistant format.")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    try:
        result = generate_text(
            args.checkpoint,
            args.prompt,
            chat=args.chat,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
            device=args.device,
        )
    except (CheckpointError, TokenizerError, OSError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    print(result["completion"])
    print(
        f"[{result['completion_tokens']} tokens in {result['seconds']} s = "
        f"{float(result['tokens_per_second']):.1f} tok/s; checkpoint {result['checkpoint']}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
