"""LiMu Helios from-scratch language model.

This package contains the independent Helios decoder-only Transformer, its
byte-level BPE tokenizer, the English dataset pipeline, pretraining and
instruction-tuning loops, checkpoint manager and evaluation code. All model
weights are initialized randomly by this package; no pretrained weights are
loaded or reused.
"""

from __future__ import annotations

from helios_lm.config import PRESETS, ModelConfig, get_config

__all__ = ["PRESETS", "ModelConfig", "get_config"]
