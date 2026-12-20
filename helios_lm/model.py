"""Independent decoder-only Transformer for LiMu Helios.

Every weight is initialized randomly by this module. No pretrained weights are
loaded. The model uses RMSNorm, rotary positional embeddings (RoPE), grouped
query causal self-attention, SwiGLU feed-forward layers and residual
connections, with an unembedding projection to the vocabulary.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from helios_lm.config import ModelConfig, get_config

IGNORE_INDEX = -100


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings. x is [batch, heads, tokens, head_dim]."""
    return (x * cos) + (_rotate_half(x) * sin)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        values = x.float()
        normalized = values * torch.rsqrt(values.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, tokens, _ = x.shape
        q = self.q_proj(x).view(batch, tokens, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, tokens, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, tokens, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k_cache = torch.cat([past_k, k], dim=2)
            v_cache = torch.cat([past_v, v], dim=2)
        else:
            k_cache, v_cache = k, v

        repeat = self.n_heads // self.n_kv_heads
        if repeat > 1:
            k_attn = k_cache.repeat_interleave(repeat, dim=1)
            v_attn = v_cache.repeat_interleave(repeat, dim=1)
        else:
            k_attn, v_attn = k_cache, v_cache

        kv_len = k_attn.shape[2]
        dropout_p = self.dropout if self.training else 0.0
        if past_kv is None:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=dropout_p, is_causal=True)
        elif tokens == 1:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, dropout_p=dropout_p, is_causal=False)
        else:
            query_positions = torch.arange(kv_len - tokens, kv_len, device=x.device)
            key_positions = torch.arange(kv_len, device=x.device)
            allowed = key_positions[None, :] <= query_positions[:, None]
            bias = torch.zeros(tokens, kv_len, device=x.device, dtype=q.dtype)
            bias = bias.masked_fill(~allowed, float("-inf"))
            out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=bias, dropout_p=dropout_p, is_causal=False
            )
        out = out.transpose(1, 2).contiguous().view(batch, tokens, self.d_model)
        return self.o_proj(out), (k_cache, v_cache)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.rms_eps)
        self.ffn = SwiGLU(config)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        self.gradient_checkpointing = False

    def _forward_no_cache(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.attn_norm(x), cos, sin, None)
        x = x + self.drop(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if self.gradient_checkpointing and self.training and past_kv is None:
            checkpoint = torch.utils.checkpoint.checkpoint
            out = checkpoint(self._forward_no_cache, x, cos, sin, use_reentrant=False)
            return out, None
        attn_out, present = self.attn(self.attn_norm(x), cos, sin, past_kv)
        x = x + self.drop(attn_out)
        x = x + self.ffn(self.ffn_norm(x))
        return x, present


class HeliosLM(nn.Module):
    """Decoder-only Transformer language model with random initialization."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        self.gradient_checkpointing = False
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        with torch.no_grad():
            self.apply(self._init_weights)
        residual_std = config.init_std / math.sqrt(2.0 * config.n_layers)
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                    if param.device.type != "meta":
                        param.normal_(0.0, residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            if module.weight.device.type != "meta":
                module.weight.normal_(0.0, self.config.init_std)
        elif isinstance(module, nn.Embedding):
            if module.weight.device.type != "meta":
                module.weight.normal_(0.0, self.config.init_std)
        elif isinstance(module, RMSNorm):
            if module.weight.device.type != "meta":
                module.weight.fill_(1.0)

    @property
    def num_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    @property
    def num_frozen_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters() if not param.requires_grad)

    def parameter_breakdown(self) -> dict[str, int]:
        groups: dict[str, int] = {
            "token_embedding": 0,
            "attention": 0,
            "feed_forward": 0,
            "rms_norms": 0,
            "lm_head": 0,
            "other": 0,
        }
        for name, param in self.named_parameters():
            count = param.numel()
            if name == "tok_emb.weight":
                groups["token_embedding"] += count
            elif ".attn." in name:
                groups["attention"] += count
            elif ".ffn." in name:
                groups["feed_forward"] += count
            elif "norm" in name:
                groups["rms_norms"] += count
            elif name.startswith("lm_head."):
                groups["lm_head"] += count
            else:
                groups["other"] += count
        return groups

    def summary(self) -> dict[str, Any]:
        breakdown = self.parameter_breakdown()
        return {
            "preset": self.config.name,
            "config": self.config.to_dict(),
            "configured_estimate": self.config.estimate_parameters(),
            "actual_parameters": self.num_parameters,
            "trainable_parameters": self.num_trainable_parameters,
            "frozen_parameters": self.num_frozen_parameters,
            "breakdown": breakdown,
            "breakdown_sum": sum(breakdown.values()),
        }

    def _rope(self, length: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._rope_cache
        if cached is None or cached[0].shape[0] < length or cached[0].device != device:
            head_dim = self.config.head_dim
            inv_freq = 1.0 / (
                self.config.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
            )
            positions = torch.arange(max(length, self.config.max_seq_len), dtype=torch.float32, device=device)
            freqs = torch.outer(positions, inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            cached = (emb.cos(), emb.sin())
            self._rope_cache = cached
        cos, sin = cached
        return cos[:length], sin[:length]

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        batch, tokens = input_ids.shape
        offset = 0 if past_kv is None else int(past_kv[0][0].shape[2])
        if offset + tokens > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {offset + tokens} exceeds model context length {self.config.max_seq_len}."
            )
        cos, sin = self._rope(offset + tokens, input_ids.device, torch.float32)
        cos = cos[offset : offset + tokens].to(dtype=torch.float32)[None, None, :, :]
        sin = sin[offset : offset + tokens].to(dtype=torch.float32)[None, None, :, :]

        x = self.drop(self.tok_emb(input_ids))
        present: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, block in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv[index]
            x, layer_present = block(x, cos, sin, layer_past)
            if use_cache and layer_present is not None:
                present.append(layer_present)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return logits, loss, (present if use_cache else None)

    @torch.no_grad()
    def stream_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
    ) -> Iterator[int]:
        """Yield generated token ids one at a time using a KV cache."""
        self.eval()
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("stream_generate expects input_ids with shape [1, tokens].")
        context = self.config.max_seq_len
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token.")
        if input_ids.shape[1] > context:
            input_ids = input_ids[:, -context:]
        if seed is not None:
            generator = torch.Generator(device=input_ids.device)
            generator.manual_seed(int(seed))
        else:
            generator = None
        generated = input_ids.clone()
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        for _ in range(max_new_tokens):
            if generated.shape[1] >= context:
                break
            if past_kv is None:
                logits, _, past_kv = self(input_ids, past_kv=None, use_cache=True)
            else:
                logits, _, past_kv = self(generated[:, -1:], past_kv=past_kv, use_cache=True)
            next_logits = logits[0, -1, :].float().clone()
            if repetition_penalty and repetition_penalty != 1.0:
                seen = torch.unique(generated[0])
                values = next_logits[seen]
                next_logits[seen] = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)
            if temperature is None or temperature <= 0:
                next_token = int(torch.argmax(next_logits).item())
            else:
                next_logits = next_logits / float(temperature)
                if top_k and 0 < top_k < next_logits.numel():
                    threshold = torch.topk(next_logits, top_k).values[-1]
                    next_logits[next_logits < threshold] = float("-inf")
                probabilities = F.softmax(next_logits, dim=-1)
                if top_p and 0.0 < top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative - sorted_probs > top_p
                    sorted_probs[remove] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum()
                    choice = torch.multinomial(sorted_probs, 1, generator=generator)
                    next_token = int(sorted_indices[choice].item())
                else:
                    next_token = int(torch.multinomial(probabilities, 1, generator=generator).item())
            generated = torch.cat([generated, torch.tensor([[next_token]], device=generated.device)], dim=1)
            yield next_token
            if eos_token_id is not None and next_token == eos_token_id:
                break

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, **kwargs: Any) -> list[int]:
        return list(self.stream_generate(input_ids, max_new_tokens, **kwargs))


def verify_parameters(config: ModelConfig) -> dict[str, Any]:
    """Instantiate the config on the meta device and compare real vs estimated counts."""
    with torch.device("meta"):
        model = HeliosLM(config)
    instantiated = sum(param.numel() for param in model.parameters())
    estimated = config.estimate_parameters()
    return {
        "preset": config.name,
        "configured_estimate": estimated,
        "instantiated_meta_parameters": instantiated,
        "match": instantiated == estimated,
        "target_parameters": config.target_parameters,
        "in_final_target_range": 1_500_000_000 <= instantiated <= 2_000_000_000,
    }


def verify_preset(name: str) -> dict[str, Any]:
    return verify_parameters(get_config(name))


if __name__ == "__main__":
    from helios_lm.config import preset_table

    for row in preset_table():
        result = verify_parameters(get_config(str(row["preset"])))
        print(
            f"{row['preset']:<10} estimate={result['configured_estimate']:>13,} "
            f"meta_actual={result['instantiated_meta_parameters']:>13,} match={result['match']} "
            f"in_1.5B_2B={result['in_final_target_range']}"
        )
