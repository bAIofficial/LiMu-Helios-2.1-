"""CLI for LoRA / QLoRA supervised fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = Path(__file__).resolve().parent
# training/tokenize.py must not shadow the standard-library tokenize module.
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIR]
sys.path.insert(0, str(ROOT))

from training.finetune import TrainingError, load_training_config, run_finetune  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune a LoRA/QLoRA adapter for LiMu Helios 2.1 (not pretraining)."
    )
    parser.add_argument("--config", default=None, help="YAML config (default: training/training_config.yaml)")
    parser.add_argument("--method", choices=["lora", "qlora"], default=None)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--validation-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="-1 uses epochs; small values are useful for tests")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default=None)
    parser.add_argument("--save-steps", type=int, default=None, help="Checkpoint/eval interval in optimizer steps")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--no-gradient-checkpointing", action="store_true", help="Disable gradient checkpointing")
    parser.add_argument("--resume-from-checkpoint", default=None, help="Checkpoint directory or 'auto'")
    parser.add_argument(
        "--print-config", action="store_true", help="Validate and print the effective config, then exit"
    )
    args = parser.parse_args(argv)

    overrides: dict[str, object] = {
        "method": args.method,
        "base_model": args.base_model,
        "train_file": args.train_file,
        "validation_file": args.validation_file,
        "output_dir": args.output_dir,
        "max_steps": args.max_steps,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "precision": args.precision,
        "save_steps": args.save_steps,
        "eval_steps": args.save_steps,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "resume_from_checkpoint": args.resume_from_checkpoint,
    }
    if args.no_gradient_checkpointing:
        overrides["gradient_checkpointing"] = False
    overrides = {key: value for key, value in overrides.items() if value is not None}
    try:
        if args.print_config:
            config = load_training_config(args.config, overrides)
            print(json.dumps(config, indent=2, default=str))
            return 0
        manifest = run_finetune(args.config, overrides, progress=lambda message: print(message, flush=True))
    except TrainingError as exc:
        print(f"Training error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nTraining interrupted. Checkpoints saved so far remain in the output directory.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1

    print("")
    print("Training manifest")
    print(f"  Base model        : {manifest['base_model']}")
    print(f"  Method / precision: {manifest['method']} / {manifest['precision']} on {manifest['device']}")
    print(f"  Trainable params  : {manifest['trainable_parameters']:,} / {manifest['total_parameters']:,}")
    print(f"  Train / val rows  : {manifest['train_examples']} / {manifest['validation_examples']}")
    print(f"  Train loss        : {manifest['train_metrics'].get('train_loss')}")
    if manifest.get("eval_metrics"):
        print(f"  Eval loss         : {manifest['eval_metrics'].get('eval_loss')}")
    print(f"  Adapter directory : {manifest['adapter_dir']}")
    print("  Note: this is an adapter, not a GGUF model. See docs/TRAINING.md for evaluation and export.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
