"""Real LoRA / QLoRA supervised fine-tuning for LiMu Helios 2.1.

The pipeline trains a small adapter on top of a Hugging Face base model. It
never pretrains a model from scratch and never claims an improvement that was
not measured on a validation set.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from core.configuration import PROJECT_ROOT
from training.clean_dataset import DatasetError, clean_records, read_jsonl
from training.tokenize import tokenize_records

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "training" / "training_config.yaml"
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class TrainingError(RuntimeError):
    """Raised for invalid training configuration or missing optional packages."""


class ChatDataCollator:
    """Pad variable-length tokenized conversations for causal language modeling."""

    def __init__(self, pad_token_id: int, torch_module: Any) -> None:
        self.pad_token_id = pad_token_id
        self.torch = torch_module

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_length = max(len(feature["input_ids"]) for feature in features)
        batch_input_ids: list[list[int]] = []
        batch_attention: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for feature in features:
            padding = max_length - len(feature["input_ids"])
            batch_input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            batch_attention.append(feature["attention_mask"] + [0] * padding)
            batch_labels.append(feature["labels"] + [-100] * padding)
        return {
            "input_ids": self.torch.tensor(batch_input_ids, dtype=self.torch.long),
            "attention_mask": self.torch.tensor(batch_attention, dtype=self.torch.long),
            "labels": self.torch.tensor(batch_labels, dtype=self.torch.long),
        }


def _resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def load_training_config(
    config_path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise TrainingError(f"Training configuration not found: {path}")
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise TrainingError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise TrainingError("Training configuration must be a mapping.")
    for key, value in (overrides or {}).items():
        if value is not None:
            config[key] = value
    config.setdefault("base_model", "Qwen/Qwen2.5-0.5B-Instruct")
    config.setdefault("method", "lora")
    config.setdefault("output_dir", "models/finetuned/helios-sft-v1")
    config.setdefault("train_file", "")
    config.setdefault("validation_file", None)
    config.setdefault("max_seq_length", 512)
    config.setdefault("epochs", 1)
    config.setdefault("max_steps", -1)
    config.setdefault("per_device_train_batch_size", 1)
    config.setdefault("per_device_eval_batch_size", 1)
    config.setdefault("gradient_accumulation_steps", 8)
    config.setdefault("learning_rate", 0.0002)
    config.setdefault("lr_scheduler_type", "cosine")
    config.setdefault("warmup_ratio", 0.03)
    config.setdefault("weight_decay", 0.01)
    config.setdefault("lora_r", 16)
    config.setdefault("lora_alpha", 32)
    config.setdefault("lora_dropout", 0.05)
    config.setdefault("target_modules", list(DEFAULT_TARGET_MODULES))
    config.setdefault("precision", "auto")
    config.setdefault("gradient_checkpointing", True)
    config.setdefault("logging_steps", 1)
    config.setdefault("save_steps", 25)
    config.setdefault("eval_steps", 25)
    config.setdefault("save_total_limit", 3)
    config.setdefault("seed", 42)
    config.setdefault("resume_from_checkpoint", None)
    config.setdefault("trust_remote_code", False)

    method = str(config["method"]).lower()
    if method not in {"lora", "qlora"}:
        raise TrainingError("method must be 'lora' or 'qlora'.")
    config["method"] = method
    precision = str(config["precision"]).lower()
    if precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise TrainingError("precision must be auto, fp32, fp16 or bf16.")
    config["precision"] = precision
    if int(config["max_seq_length"]) < 16:
        raise TrainingError("max_seq_length must be at least 16.")
    if int(config["max_steps"]) < -1:
        raise TrainingError("max_steps must be -1 (use epochs) or a non-negative integer.")
    if not config["train_file"]:
        raise TrainingError("train_file is required.")
    config["train_file"] = str(_resolve_path(config["train_file"]))
    if config.get("validation_file"):
        config["validation_file"] = str(_resolve_path(config["validation_file"]))
    config["output_dir"] = str(_resolve_path(config["output_dir"]))
    resume = config.get("resume_from_checkpoint")
    if isinstance(resume, str) and resume and resume.lower() != "auto":
        config["resume_from_checkpoint"] = str(_resolve_path(resume))
    if not isinstance(config["target_modules"], list) or not config["target_modules"]:
        raise TrainingError("target_modules must be a non-empty list.")
    return config


def _load_records(path: Path) -> list[dict[str, Any]]:
    try:
        raw = read_jsonl(path)
        records, report = clean_records(raw)
    except DatasetError as exc:
        raise TrainingError(str(exc)) from exc
    if not records:
        raise TrainingError(f"No valid training records in {path}: {report.to_dict()}")
    return records


def _resolve_precision(config: dict[str, Any], torch: Any, cuda_available: bool) -> str:
    precision = str(config["precision"])
    if precision == "auto":
        if not cuda_available:
            return "fp32"
        try:
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        except Exception:
            return "fp16"
    if not cuda_available and precision != "fp32":
        raise TrainingError(
            f"precision '{precision}' needs CUDA. On CPU use precision: auto or fp32. "
            "For faster training on an NVIDIA GPU, install a CUDA build of PyTorch."
        )
    return precision


def run_finetune(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run LoRA or QLoRA training and return the written training manifest."""

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    try:
        import torch
        import transformers
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise TrainingError(
            "Training dependencies are missing. Install them first: pip install -r requirements-training.txt"
        ) from exc
    try:
        from datasets import Dataset  # type: ignore[attr-defined]
    except ImportError as exc:
        raise TrainingError("The 'datasets' package is required for fine-tuning.") from exc
    import peft

    config = load_training_config(config_path, overrides)
    cuda_available = bool(torch.cuda.is_available())
    device = "cuda" if cuda_available else "cpu"
    precision = _resolve_precision(config, torch, cuda_available)
    if config["method"] == "qlora":
        if not cuda_available:
            raise TrainingError(
                "QLoRA needs an NVIDIA CUDA GPU. No CUDA device is available. "
                "Use method: lora on CPU/GPU, or run on a CUDA machine."
            )
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise TrainingError(
                "QLoRA needs bitsandbytes and a CUDA GPU. It is not installed or not usable here. "
                "On Windows, use method: lora with Qwen2.5-0.5B-Instruct, or run QLoRA under WSL2/Linux. "
                "QLoRA is not silently replaced by LoRA."
            ) from exc

    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if cuda_available:
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    say(f"Device: {device}; precision: {precision}; method: {config['method']}")
    if cuda_available:
        try:
            say(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    else:
        say("No CUDA GPU detected: training will be slow on CPU. Use a tiny model for smoke tests.")

    base_model = str(config["base_model"])
    trust_remote_code = bool(config["trust_remote_code"])
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code, use_fast=True)
    except Exception as exc:
        raise TrainingError(f"Cannot load tokenizer for '{base_model}': {exc}") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    model_dtype = dtype_map[precision]
    common_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    say(f"Loading base model: {base_model}")
    model: Any
    if config["method"] == "qlora":
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                base_model, quantization_config=bnb_config, device_map={"": 0}, **common_kwargs
            )
        except Exception as exc:
            raise TrainingError(f"Cannot load '{base_model}' in 4-bit mode: {exc}") from exc
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=bool(config["gradient_checkpointing"])
        )
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(base_model, dtype=model_dtype, **common_kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=model_dtype, **common_kwargs)
        except Exception as exc:
            raise TrainingError(f"Cannot load base model '{base_model}': {exc}") from exc
        model.to(device)

    if hasattr(model, "config"):
        model.config.use_cache = False
    if bool(config["gradient_checkpointing"]) and config["method"] == "lora":
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        target_modules=list(config["target_modules"]),
    )
    try:
        model = get_peft_model(model, lora_config)
    except Exception as exc:
        raise TrainingError(
            f"Cannot attach LoRA adapters to target modules {config['target_modules']}: {exc}. "
            "Check target_modules for this architecture."
        ) from exc
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    say(f"Trainable parameters: {trainable:,} / {total:,} ({trainable * 100 / max(total, 1):.2f}%)")

    train_records = _load_records(Path(config["train_file"]))
    max_length = int(config["max_seq_length"])
    train_features = tokenize_records(train_records, tokenizer, max_length)
    if not train_features:
        raise TrainingError("No training examples remained after tokenization.")
    validation_features: list[dict[str, list[int]]] = []
    if config.get("validation_file"):
        validation_path = Path(str(config["validation_file"]))
        if validation_path.is_file():
            validation_records = _load_records(validation_path)
            validation_features = tokenize_records(validation_records, tokenizer, max_length)
    say(
        f"Tokenized examples: train={len(train_features)}, validation={len(validation_features)}; max length={max_length}"
    )

    train_dataset = Dataset.from_list(train_features)
    eval_dataset = Dataset.from_list(validation_features) if validation_features else None
    collator = ChatDataCollator(pad_token_id=pad_token_id, torch_module=torch)

    eval_strategy = "steps" if eval_dataset is not None and int(config["eval_steps"]) > 0 else "no"
    max_steps = int(config["max_steps"])
    if max_steps > 0:
        planned_steps = max_steps
    else:
        effective_batch = max(
            1, int(config["per_device_train_batch_size"]) * int(config["gradient_accumulation_steps"])
        )
        steps_per_epoch = math.ceil(len(train_features) / effective_batch)
        planned_steps = max(1, int(math.ceil(steps_per_epoch * float(config["epochs"]))))
    warmup_steps = int(planned_steps * float(config["warmup_ratio"])) if float(config["warmup_ratio"]) > 0 else 0
    training_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": float(config["epochs"]),
        "max_steps": max_steps,
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(config["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "learning_rate": float(config["learning_rate"]),
        "lr_scheduler_type": str(config["lr_scheduler_type"]),
        "warmup_steps": warmup_steps,
        "weight_decay": float(config["weight_decay"]),
        "logging_steps": max(1, int(config["logging_steps"])),
        "save_steps": max(1, int(config["save_steps"])),
        "eval_steps": max(1, int(config["eval_steps"])),
        "eval_strategy": eval_strategy,
        "save_strategy": "steps",
        "save_total_limit": max(1, int(config["save_total_limit"])),
        "report_to": [],
        "fp16": precision == "fp16",
        "bf16": precision == "bf16",
        "gradient_checkpointing": bool(config["gradient_checkpointing"]),
        "optim": "paged_adamw_8bit" if config["method"] == "qlora" else "adamw_torch",
        "seed": seed,
        "data_seed": seed,
        "remove_unused_columns": False,
    }
    try:
        training_args = TrainingArguments(**training_kwargs)
    except TypeError:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
        training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }
    trainer_kwargs["processing_class"] = tokenizer
    try:
        trainer = Trainer(**trainer_kwargs)
    except TypeError:
        # Older transformers versions use the "tokenizer" keyword instead.
        trainer_kwargs.pop("processing_class", None)
        trainer_kwargs["tokenizer"] = tokenizer
        trainer = Trainer(**trainer_kwargs)

    resume = config.get("resume_from_checkpoint")
    resume_arg: str | None = str(resume) if resume not in (None, "", False) else None
    if resume_arg and not Path(resume_arg).exists():
        raise TrainingError(f"resume_from_checkpoint path does not exist: {resume_arg}")
    say("Starting training ...")
    train_output = trainer.train(resume_from_checkpoint=resume_arg)
    train_metrics = dict(train_output.metrics)
    eval_metrics: dict[str, Any] | None = None
    if eval_dataset is not None:
        eval_metrics = {key: float(value) for key, value in trainer.evaluate().items()}

    adapter_dir = out_dir / "adapter"
    tokenizer_dir = out_dir / "tokenizer"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(tokenizer_dir))
    try:
        trainer.save_state()
    except Exception:
        pass

    cuda_device_name = None
    if cuda_available:
        try:
            cuda_device_name = torch.cuda.get_device_name(0)
        except Exception:
            cuda_device_name = None
    manifest: dict[str, Any] = {
        "format": "limu-helios-finetune-v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_model": base_model,
        "method": config["method"],
        "precision": precision,
        "device": device,
        "gpu": cuda_device_name,
        "train_examples": len(train_features),
        "validation_examples": len(validation_features),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "adapter_dir": str(adapter_dir),
        "tokenizer_dir": str(tokenizer_dir),
        "resume_from_checkpoint": resume_arg,
        "config": config,
        "packages": {
            "torch": getattr(torch, "__version__", "unknown"),
            "transformers": getattr(transformers, "__version__", "unknown"),
            "peft": getattr(peft, "__version__", "unknown"),
        },
        "note": "Adapter trained on the configured SFT dataset. This manifest reports only measured loss values.",
    }
    manifest_path = out_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    say(f"Training complete. Adapter saved to {adapter_dir}")
    return manifest
