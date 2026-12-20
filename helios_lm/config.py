"""Architecture configuration and parameter-count estimation for Helios models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """A decoder-only Transformer configuration.

    The parameter estimate and the real model use the same structure: token
    embedding, per-layer attention (Q, K, V, O projections with grouped-query
    attention), SwiGLU feed-forward layers, RMSNorm weights, a final RMSNorm
    and (unless tied) an output projection. There are no bias terms.
    """

    name: str
    description: str
    vocab_size: int = 2048
    d_model: int = 192
    n_layers: int = 3
    n_heads: int = 4
    n_kv_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    tie_embeddings: bool = True
    dropout: float = 0.0
    init_std: float = 0.02
    target_parameters: int | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.vocab_size < 260:
            raise ValueError("vocab_size must be at least 260 (bytes plus special tokens).")
        if self.d_model <= 0 or self.n_layers <= 0 or self.d_ff <= 0:
            raise ValueError("d_model, n_layers and d_ff must be positive.")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads (grouped-query attention).")
        if self.max_seq_len < 16:
            raise ValueError("max_seq_len must be at least 16.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1).")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        fields = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        return cls(**fields)

    def estimate_breakdown(self) -> dict[str, int]:
        """Analytic parameter count for each component (no tensors are allocated)."""
        d = self.d_model
        head_dim = self.head_dim
        kv = self.n_kv_heads * head_dim
        ff = self.d_ff
        per_layer = {
            "attention_q": d * d,
            "attention_k": d * kv,
            "attention_v": d * kv,
            "attention_o": d * d,
            "ffn_gate": d * ff,
            "ffn_up": d * ff,
            "ffn_down": ff * d,
            "norms": 2 * d,
        }
        embedding = self.vocab_size * d
        lm_head = 0 if self.tie_embeddings else self.vocab_size * d
        return {
            "token_embedding": embedding,
            "attention": self.n_layers * sum(per_layer[k] for k in per_layer if k.startswith("attention_")),
            "feed_forward": self.n_layers * sum(per_layer[k] for k in per_layer if k.startswith("ffn_")),
            "rms_norms": self.n_layers * per_layer["norms"] + d,
            "lm_head": lm_head,
        }

    def estimate_parameters(self) -> int:
        return sum(self.estimate_breakdown().values())


PRESETS: dict[str, ModelConfig] = {
    "prototype": ModelConfig(
        name="prototype",
        description="Small prototype that can be genuinely trained on the development machine (CPU or 6 GB GPU).",
        vocab_size=2048,
        d_model=192,
        n_layers=3,
        n_heads=4,
        n_kv_heads=4,
        d_ff=512,
        max_seq_len=128,
        target_parameters=1_700_000,
    ),
    "100m": ModelConfig(
        name="100m",
        description="Stage 2 milestone (~100M parameters). Not trained yet.",
        vocab_size=16384,
        d_model=768,
        n_layers=14,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        max_seq_len=1024,
        target_parameters=100_000_000,
    ),
    "300m": ModelConfig(
        name="300m",
        description="Stage 3 milestone (~300M parameters). Not trained yet.",
        vocab_size=16384,
        d_model=1024,
        n_layers=24,
        n_heads=8,
        n_kv_heads=4,
        d_ff=2816,
        max_seq_len=1024,
        target_parameters=300_000_000,
    ),
    "500m": ModelConfig(
        name="500m",
        description="Stage 3 milestone (~500M parameters). Not trained yet.",
        vocab_size=16384,
        d_model=1280,
        n_layers=24,
        n_heads=10,
        n_kv_heads=5,
        d_ff=3840,
        max_seq_len=1024,
        target_parameters=500_000_000,
    ),
    "1b": ModelConfig(
        name="1b",
        description="Stage 4 milestone (~1B parameters). Not trained yet.",
        vocab_size=32768,
        d_model=1536,
        n_layers=34,
        n_heads=12,
        n_kv_heads=4,
        d_ff=4608,
        max_seq_len=2048,
        target_parameters=1_000_000_000,
    ),
    "final": ModelConfig(
        name="final",
        description=(
            "Stage 5 target architecture (~1.68B parameters, inside the 1.5B-2B target). "
            "Instantiated on the meta device only; no weights were trained."
        ),
        vocab_size=32768,
        d_model=2048,
        n_layers=32,
        n_heads=16,
        n_kv_heads=8,
        d_ff=6144,
        max_seq_len=4096,
        target_parameters=1_700_000_000,
    ),
}

TARGET_MIN_PARAMETERS = 1_500_000_000
TARGET_MAX_PARAMETERS = 2_000_000_000


def get_config(name: str) -> ModelConfig:
    key = name.strip().lower()
    if key not in PRESETS:
        known = ", ".join(PRESETS)
        raise ValueError(f"Unknown Helios model preset '{name}'. Known presets: {known}.")
    return PRESETS[key]


def preset_table() -> list[dict[str, Any]]:
    """Return name, configured estimate and target range status for every preset."""
    rows: list[dict[str, Any]] = []
    for key, config in PRESETS.items():
        estimate = config.estimate_parameters()
        rows.append(
            {
                "preset": key,
                "description": config.description,
                "configured_parameters": estimate,
                "target_parameters": config.target_parameters,
                "in_final_target_range": TARGET_MIN_PARAMETERS <= estimate <= TARGET_MAX_PARAMETERS,
            }
        )
    return rows
