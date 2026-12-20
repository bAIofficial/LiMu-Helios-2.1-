"""PyTorch inference backend for the from-scratch LiMu Helios language model.

The backend loads a Helios checkpoint (weights, config, tokenizer) created by
``helios_lm`` and exposes the same streaming chat interface as the llama.cpp
backend, so the existing terminal, memory and knowledge systems can use it.
"""

from __future__ import annotations

import codecs
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from core.configuration import PROJECT_ROOT
from core.inference import BackendInfo, GenerationMetrics, InferenceError
from core.logging import get_logger

log = get_logger("helios_backend")


def format_chat_messages(messages: list[dict[str, str]]) -> str:
    """Turn a chat message list into the Helios User/Assistant prompt format."""
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = str(message.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"Instructions: {content}\n")
        elif role == "assistant":
            parts.append(f"<|assistant|>{content}<|endoftext|>")
        else:
            parts.append(f"<|user|>{content}")
    prompt = "".join(parts)
    if not prompt.rstrip().endswith("<|assistant|>"):
        prompt += "<|assistant|>"
    return prompt


def fit_chat_prompt(tokenizer: Any, messages: list[dict[str, str]], budget: int) -> list[int]:
    """Encode chat messages so they fit in ``budget`` tokens.

    When the full prompt (system prompt and history) is too long for a small
    model, keep only the last user message in the Helios User/Assistant format
    and cut it to fit. The system prompt is dropped in that case.
    """
    full = tokenizer.encode(format_chat_messages(messages))
    if len(full) <= budget:
        return full or [tokenizer.eos_id]
    if budget < 2:
        return [tokenizer.eos_id]
    user_text = ""
    for message in reversed(messages):
        if str(message.get("role", "")) == "user":
            user_text = str(message.get("content", "")).strip()
            if user_text:
                break
    user_ids = tokenizer.encode(user_text)
    return [tokenizer.user_id, *user_ids[: budget - 2], tokenizer.assistant_id]


def _resolve_device(requested: str) -> Any:
    from helios_lm.train import resolve_device

    return resolve_device(requested)


class HeliosBackend:
    """Inference backend for a Helios from-scratch checkpoint."""

    def __init__(
        self,
        *,
        checkpoint: str | Path,
        tokenizer: str | Path | None = None,
        device: str = "auto",
        context_length: int | None = None,
        max_new_tokens: int = 256,
    ) -> None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        tokenizer_path = Path(tokenizer) if tokenizer else None
        if tokenizer_path is not None and not tokenizer_path.is_absolute():
            tokenizer_path = PROJECT_ROOT / tokenizer_path
        self.checkpoint = checkpoint_path
        self.tokenizer_path = tokenizer_path
        self.device_requested = device
        self.context_override = context_length
        self.max_new_tokens = max_new_tokens
        self.backend = "cpu"
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_seconds: float | None = None
        self.last_metrics = GenerationMetrics()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        try:
            from helios_lm.checkpoint import CheckpointError, load_checkpoint
            from helios_lm.tokenizer import ByteBPETokenizer, TokenizerError
        except ImportError as exc:
            raise InferenceError(
                "The native Helios runtime needs PyTorch. Install the training dependencies: "
                "pip install -r requirements-training.txt"
            ) from exc
        started = time.perf_counter()
        if not self.checkpoint.is_dir():
            raise InferenceError(
                f"Helios checkpoint not found: {self.checkpoint}. Train one with python -m helios_lm.train."
            )
        device = _resolve_device(self.device_requested)
        try:
            loaded = load_checkpoint(self.checkpoint, map_location=device)
            tokenizer = ByteBPETokenizer.load(self.tokenizer_path or loaded["tokenizer_path"])
        except (CheckpointError, TokenizerError, OSError, ValueError) as exc:
            raise InferenceError(str(exc)) from exc
        model = loaded["model"]
        model.eval()
        if self.context_override is not None:
            model.config = model.config.__class__.from_dict(
                {**model.config.to_dict(), "max_seq_len": int(self.context_override)}
            )
        self._model = model
        self._tokenizer = tokenizer
        self.backend = str(device.type)
        self._load_seconds = time.perf_counter() - started
        log.info(
            "Helios checkpoint loaded: %s (%s parameters on %s) in %.2f s",
            self.checkpoint,
            model.num_parameters,
            device,
            self._load_seconds,
        )

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._load_seconds = None

    def info(self) -> BackendInfo:
        context = int(self._model.config.max_seq_len) if self._model is not None else self.context_override
        return BackendInfo(
            loaded=self.loaded,
            backend=self.backend,
            executable="helios_lm (PyTorch, from scratch)",
            model_path=str(self.checkpoint),
            port=None,
            context_length=context,
            gpu_layers_requested=0,
            gpu_layers_loaded=0,
            gpu_layers_total=0,
            gpu_model_buffer_mb=None,
            load_seconds=self._load_seconds,
        )

    def chat_stream(self, messages: list[dict[str, str]], params: dict[str, Any]) -> Iterator[str]:
        if not self.loaded:
            raise InferenceError("Helios model is not loaded.")
        import torch

        model = self._model
        tokenizer = self._tokenizer
        context = int(model.config.max_seq_len)
        max_tokens = int(params.get("max_tokens", 256))
        # Keep room for the reply. The prototype has a 128-token context, so the
        # full chat prompt would leave room for only one token without this.
        reserve = max(16, min(64, context // 2)) if context >= 32 else max(1, context // 2)
        prompt_ids = fit_chat_prompt(tokenizer, messages, budget=max(1, context - reserve))
        max_new = max(1, min(max_tokens, self.max_new_tokens, context - len(prompt_ids)))
        seed_value = int(params.get("seed", -1))
        seed = None if seed_value < 0 else seed_value
        device = "cuda" if self.backend == "cuda" else "cpu"
        started = time.perf_counter()
        first_token_seconds: float | None = None
        completion_tokens = 0
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        produced_any = False
        for token_id in model.stream_generate(
            tensor,
            max_new,
            temperature=float(params.get("temperature", 0.8)),
            top_k=int(params.get("top_k", 40)),
            top_p=float(params.get("top_p", 0.95)),
            repetition_penalty=float(params.get("repeat_penalty", 1.0)),
            eos_token_id=tokenizer.eos_id,
            seed=seed,
        ):
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - started
            completion_tokens += 1
            token_bytes = tokenizer.id_to_bytes[token_id]
            if token_bytes is None:
                continue
            text = decoder.decode(token_bytes)
            if text:
                produced_any = True
                yield text
        tail = decoder.decode(b"", final=True)
        if tail:
            produced_any = True
            yield tail
        elapsed = max(time.perf_counter() - started, 1e-6)
        self.last_metrics = GenerationMetrics(
            prompt_tokens=len(prompt_ids),
            completion_tokens=completion_tokens,
            seconds=round(elapsed, 4),
            tokens_per_second=completion_tokens / elapsed,
            token_source="helio-stream",
            first_token_seconds=round(first_token_seconds, 4) if first_token_seconds is not None else None,
        )
        if not produced_any:
            log.warning("Helios model produced no text for this prompt.")
