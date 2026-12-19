"""Benchmarks and reproducible evaluations for LiMu Helios 2.1.

Every number in a report is measured at run time. No benchmark result is
stored as a constant or copied from another machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_DIR = Path(__file__).resolve().parent
# training/tokenize.py must not shadow the standard-library tokenize module.
# This must run before importing dataclasses/inspect, which import tokenize.
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIR]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from dataclasses import asdict  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from typing import Any  # noqa: E402

from core.configuration import ConfigError, load_config  # noqa: E402
from core.engine import HeliosEngine  # noqa: E402
from core.inference import InferenceError  # noqa: E402
from knowledge.citations import citation_metrics  # noqa: E402
from knowledge.document_loader import LoadedDocument  # noqa: E402
from knowledge.ingestion import KnowledgeIngestion  # noqa: E402
from knowledge.retriever import Retriever  # noqa: E402
from knowledge.vector_store import KnowledgeStore  # noqa: E402
from monitoring.system_stats import collect_system_snapshot  # noqa: E402
from training.clean_dataset import DatasetError, clean_records, read_jsonl  # noqa: E402

EVAL_DIR_NAME = "eval"


class EvaluationError(RuntimeError):
    """Raised when an evaluation cannot be completed."""


def _now_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def _write_report(engine: HeliosEngine, prefix: str, data: dict[str, Any]) -> Path:
    reports_dir = engine.config.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{prefix}-{_now_stamp()}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise EvaluationError(f"Evaluation dataset not found: {path}")
    items: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"{path}: invalid JSON on line {number}: {exc}") from exc
        if not isinstance(item, dict):
            raise EvaluationError(f"{path}: line {number} is not a JSON object.")
        items.append(item)
    return items


def keyword_coverage(text: str, groups: list[list[str]]) -> tuple[float, list[bool]]:
    """Fraction of keyword groups with at least one keyword present in the text."""
    lowered = text.lower()
    matched: list[bool] = []
    for group in groups:
        if not group:
            continue
        matched.append(any(word.lower() in lowered for word in group if word))
    if not matched:
        return 0.0, []
    return sum(1 for value in matched if value) / len(matched), matched


# ----------------------------------------------------------------- benchmark
def run_benchmark(engine: HeliosEngine, progress: Any = None) -> dict[str, Any]:
    """Measure real load, generation and retrieval performance."""
    if not engine.model_loaded or engine.backend is None:
        raise EvaluationError("A loaded model is required for the benchmark.")
    backend = engine.backend
    backend_info = backend.info()
    prompts = [
        ("short_explanation", "Explain in three sentences why the sky is blue."),
        (
            "code_generation",
            "Write a Python function that returns the sum of a list of integers, with a short example.",
        ),
    ]
    params = asdict(engine.config.generation)
    params["max_tokens"] = max(16, min(128, int(params["max_tokens"])))
    generations: list[dict[str, Any]] = []
    for name, prompt in prompts:
        if progress is not None:
            progress(f"  Generating benchmark sample: {name} ...")
        text_parts: list[str] = []
        for token in backend.chat_stream([{"role": "user", "content": prompt}], params):
            text_parts.append(token)
        metrics = backend.last_metrics
        generations.append(
            {
                "name": name,
                "prompt": prompt,
                "response_chars": len("".join(text_parts)),
                "completion_tokens": metrics.completion_tokens,
                "token_source": metrics.token_source,
                "seconds": round(metrics.seconds, 4),
                "tokens_per_second": round(metrics.tokens_per_second, 3),
                "first_token_seconds": metrics.first_token_seconds,
            }
        )

    retrieval: dict[str, Any] | None = None
    if engine.knowledge_store.chunk_count() > 0:
        warm_started = time.perf_counter()
        try:
            engine.embeddings.warm_up()
            warmup_seconds: float | None = time.perf_counter() - warm_started
        except Exception as exc:
            warmup_seconds = None
            retrieval = {
                "error": str(exc),
                "latency_seconds": None,
                "returned": 0,
                "chunks": engine.knowledge_store.chunk_count(),
            }
        if retrieval is None:
            engine.retriever.search("local knowledge retrieval benchmark")
            retrieval = {
                "latency_seconds": engine.retriever.last_latency_seconds,
                "returned": len(engine.retriever.last_results),
                "chunks": engine.knowledge_store.chunk_count(),
                "embedding_model_warmup_seconds": round(warmup_seconds, 4) if warmup_seconds is not None else None,
                "error": engine.retriever.last_error,
            }
    report: dict[str, Any] = {
        "kind": "limu-helios-benchmark",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_id": engine.active_model_id,
        "backend": backend_info.backend,
        "gpu_layers_loaded": backend_info.gpu_layers_loaded,
        "gpu_layers_total": backend_info.gpu_layers_total,
        "model_load_seconds": engine.performance.model_load_seconds,
        "generation_params": params,
        "generations": generations,
        "retrieval": retrieval,
        "system": collect_system_snapshot(include_gpu=True).to_dict(),
        "hardware": engine.hardware.to_dict(),
    }
    path = _write_report(engine, "benchmark", report)
    report["report_path"] = str(path)
    return report


# ---------------------------------------------------------- retrieval eval
def run_retrieval_eval(engine: HeliosEngine) -> dict[str, Any]:
    """Evaluate hybrid retrieval and source attribution on the mini corpus."""
    eval_dir = engine.config.datasets_dir / EVAL_DIR_NAME
    corpus_path = eval_dir / "retrieval_corpus.jsonl"
    questions_path = eval_dir / "retrieval_questions.jsonl"
    corpus = load_jsonl(corpus_path)
    questions = load_jsonl(questions_path)
    if not corpus or not questions:
        raise EvaluationError("The retrieval evaluation corpus or question file is empty.")

    with tempfile.TemporaryDirectory(prefix="helios-retrieval-eval-") as temp_name:
        store = KnowledgeStore(Path(temp_name) / "eval-knowledge.db")
        chunk_count = 0
        try:
            ingestion = KnowledgeIngestion(engine.config, store, engine.embeddings)
            failed = 0
            for index, item in enumerate(corpus, start=1):
                document = LoadedDocument(
                    title=str(item["title"]),
                    text=str(item["text"]),
                    source_name=str(item.get("source_name", "Helios evaluation mini corpus")),
                    url=str(item.get("url", "")),
                    license=str(item.get("license", "CC0-1.0")),
                    category=str(item.get("category", "Evaluation")),
                    language=str(item.get("language", "en")),
                )
                result = ingestion.ingest_document(document, action="eval")
                if result.status != "ingested":
                    failed += 1
                    raise EvaluationError(f"Corpus document {index} ('{document.title}') failed: {result.message}")
            if store.chunk_count() == 0:
                raise EvaluationError("The evaluation corpus produced no chunks.")

            retriever = Retriever(store, engine.embeddings, engine.config.retrieval, engine.config.ui)
            items: list[dict[str, Any]] = []
            hit_at_1 = 0
            hit_at_k = 0
            reciprocal_rank_sum = 0.0
            citation_valid_count = 0
            latency_sum = 0.0
            k = int(engine.config.retrieval.top_k)
            for question in questions:
                query = str(question["query"])
                expected_title = str(question["expected_title"])
                results = retriever.search(query)
                titles = [result.title for result in results]
                rank = next((index + 1 for index, title in enumerate(titles) if title == expected_title), None)
                context, sources = retriever.build_context(results)
                expected_in_context = any(source["title"] == expected_title for source in sources)
                labels_ok = all(
                    source.get("citation_id") == f"S{index}" for index, source in enumerate(sources, start=1)
                )
                citations_valid = expected_in_context and labels_ok and len(context) > 0
                if rank == 1:
                    hit_at_1 += 1
                if rank is not None and rank <= k:
                    hit_at_k += 1
                if rank is not None:
                    reciprocal_rank_sum += 1.0 / rank
                if citations_valid:
                    citation_valid_count += 1
                latency = retriever.last_latency_seconds or 0.0
                latency_sum += latency
                items.append(
                    {
                        "id": question.get("id"),
                        "category": question.get("category"),
                        "query": query,
                        "expected_title": expected_title,
                        "returned_titles": titles,
                        "rank": rank,
                        "hit_at_1": rank == 1,
                        "hit_at_k": rank is not None and rank <= k,
                        "expected_in_context": expected_in_context,
                        "citations_valid": citations_valid,
                        "context_chars": len(context),
                        "latency_seconds": round(latency, 4),
                        "sources": [
                            {"citation_id": source["citation_id"], "title": source["title"]} for source in sources
                        ],
                    }
                )
            chunk_count = store.chunk_count()
        finally:
            store.close()

    count = len(items)
    summary = {
        "queries": count,
        "k": k,
        "hit_at_1": round(hit_at_1 / count, 4),
        "hit_at_k": round(hit_at_k / count, 4),
        "mrr": round(reciprocal_rank_sum / count, 4),
        "citation_validity": round(citation_valid_count / count, 4),
        "mean_latency_seconds": round(latency_sum / count, 4),
    }
    report: dict[str, Any] = {
        "kind": "limu-helios-retrieval-eval",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "description": "Hybrid semantic + keyword retrieval over a temporary database built from the bundled mini corpus.",
        "corpus": str(corpus_path),
        "questions": str(questions_path),
        "documents": len(corpus),
        "chunks": chunk_count,
        "embedding_model": engine.embeddings.model_name,
        "retrieval_config": asdict(engine.config.retrieval),
        "summary": summary,
        "items": items,
    }
    path = _write_report(engine, "retrieval-eval", report)
    report["report_path"] = str(path)
    return report


# --------------------------------------------------------- generation eval
def run_generation_eval(engine: HeliosEngine, *, limit: int = 10, progress: Any = None) -> dict[str, Any]:
    """Ask the real model evaluation questions and score keyword coverage."""
    if not engine.model_loaded or engine.backend is None:
        raise EvaluationError("A loaded model is required for generation evaluation.")
    backend = engine.backend
    path = engine.config.datasets_dir / EVAL_DIR_NAME / "generation_eval.jsonl"
    all_items = load_jsonl(path)
    if not all_items:
        raise EvaluationError("The generation evaluation dataset is empty.")
    selected = all_items[: max(1, min(int(limit), len(all_items)))]
    params = asdict(engine.config.generation)
    system_prompt = engine._system_prompt(None, 0)
    results: list[dict[str, Any]] = []
    category_scores: dict[str, list[float]] = defaultdict(list)
    invalid_citations = 0
    speeds: list[float] = []
    seconds_list: list[float] = []
    for index, item in enumerate(selected, start=1):
        prompt = str(item["prompt"])
        groups = item.get("keyword_groups") or []
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in item.get("setup") or []:
            role = str(turn.get("role", ""))
            content = str(turn.get("content", ""))
            if role in {"user", "assistant"} and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        pieces = list(backend.chat_stream(messages, params))
        answer = "".join(pieces).strip()
        metrics = backend.last_metrics
        coverage, matched = keyword_coverage(answer, groups)
        citation = citation_metrics(answer, [])
        if citation["cited"]:
            invalid_citations += 1
        category = str(item.get("category", "general"))
        category_scores[category].append(coverage)
        speeds.append(metrics.tokens_per_second)
        seconds_list.append(metrics.seconds)
        results.append(
            {
                "id": item.get("id"),
                "category": category,
                "prompt": prompt,
                "reference": item.get("reference"),
                "keyword_groups": groups,
                "keyword_groups_matched": matched,
                "keyword_coverage": round(coverage, 4),
                "answer": answer[:2000],
                "answer_chars": len(answer),
                "prompt_tokens": metrics.prompt_tokens,
                "completion_tokens": metrics.completion_tokens,
                "seconds": round(metrics.seconds, 4),
                "tokens_per_second": round(metrics.tokens_per_second, 3),
                "first_token_seconds": metrics.first_token_seconds,
                "local_citation_labels_without_sources": citation["cited"],
            }
        )
        if progress is not None:
            progress(
                f"  [{index}/{len(selected)}] {category}: keyword coverage {coverage:.2f}, "
                f"{metrics.seconds:.2f} s, {metrics.tokens_per_second:.1f} tok/s"
            )
    count = len(results)
    mean_coverage = sum(item["keyword_coverage"] for item in results) / count
    summary = {
        "items": count,
        "available_items": len(all_items),
        "keyword_coverage": round(mean_coverage, 4),
        "by_category": {name: round(sum(values) / len(values), 4) for name, values in sorted(category_scores.items())},
        "citation_accuracy": round(1.0 - invalid_citations / count, 4),
        "mean_tokens_per_second": round(sum(speeds) / count, 3),
        "mean_seconds": round(sum(seconds_list) / count, 3),
    }
    report: dict[str, Any] = {
        "kind": "limu-helios-generation-eval",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "description": "Real model responses under identical settings, scored by keyword-group coverage. No local RAG context is supplied.",
        "dataset": str(path),
        "model_id": engine.active_model_id,
        "backend": backend.info().backend,
        "generation_params": params,
        "system_prompt_chars": len(system_prompt),
        "summary": summary,
        "items": results,
    }
    report_path = _write_report(engine, "generation-eval", report)
    report["report_path"] = str(report_path)
    return report


# ---------------------------------------------------------- adapter eval
def run_adapter_eval(
    *,
    base_model: str,
    adapter_dir: str | Path,
    data_path: str | Path,
    max_length: int = 512,
    max_samples: int | None = None,
    precision: str = "auto",
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute validation cross-entropy and perplexity for a saved LoRA adapter."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise EvaluationError(
            "Adapter evaluation needs torch, transformers and peft. Install requirements-training.txt."
        ) from exc
    adapter_path = Path(adapter_dir)
    if not (adapter_path / "adapter_config.json").is_file():
        raise EvaluationError(f"No adapter_config.json found in {adapter_path}")
    try:
        raw = read_jsonl(Path(data_path))
        records, report = clean_records(raw)
    except DatasetError as exc:
        raise EvaluationError(str(exc)) from exc
    if not records:
        raise EvaluationError(f"No valid records in {data_path}: {report.to_dict()}")
    if max_samples is not None:
        records = records[: max(1, int(max_samples))]

    cuda_available = bool(torch.cuda.is_available())
    device = "cuda" if cuda_available else "cpu"
    if precision == "auto":
        if cuda_available:
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    model: Any
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, low_cpu_mem_usage=True)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, low_cpu_mem_usage=True)
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model.to(device)
        model.eval()
    except Exception as exc:
        raise EvaluationError(f"Cannot load base model or adapter: {exc}") from exc

    from training.tokenize import tokenize_messages

    losses: list[float] = []
    token_total = 0
    weighted_loss_sum = 0.0
    with torch.no_grad():
        for index, record in enumerate(records, start=1):
            encoded = tokenize_messages(record["messages"], tokenizer, max_length)
            ids = encoded["input_ids"]
            if len(ids) < 2:
                continue
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            outputs = model(input_ids=input_ids, labels=input_ids.clone())
            loss_value = float(outputs.loss.item())
            losses.append(loss_value)
            token_total += len(ids)
            weighted_loss_sum += loss_value * len(ids)
            if index % 10 == 0:
                print(f"  evaluated {index}/{len(records)} samples", flush=True)
    if not losses:
        raise EvaluationError("No samples could be evaluated.")
    mean_loss = sum(losses) / len(losses)
    weighted_loss = weighted_loss_sum / max(token_total, 1)
    report_data: dict[str, Any] = {
        "kind": "limu-helios-adapter-eval",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_model": base_model,
        "adapter_dir": str(adapter_path),
        "data": str(data_path),
        "device": device,
        "precision": precision,
        "samples": len(losses),
        "tokens": token_total,
        "max_length": max_length,
        "mean_per_example_cross_entropy": round(mean_loss, 6),
        "perplexity": round(math.exp(min(mean_loss, 100.0)), 4),
        "token_weighted_cross_entropy": round(weighted_loss, 6),
        "note": "Lower loss on this dataset is not proof of general improvement. Compare multiple datasets and keep the base-model scores.",
    }
    target_dir = reports_dir or (adapter_path / "evaluation")
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"adapter-eval-{_now_stamp()}.json"
    path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    report_data["report_path"] = str(path)
    return report_data


# ---------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Helios benchmarks, RAG evaluation or model evaluation.")
    parser.add_argument("--mode", choices=["benchmark", "retrieval", "generation", "adapter"], default="retrieval")
    parser.add_argument("--limit", type=int, default=10, help="Maximum items for generation evaluation")
    parser.add_argument("--base-model", default=None, help="Base model for adapter evaluation")
    parser.add_argument("--adapter", default=None, help="Adapter directory for adapter evaluation")
    parser.add_argument("--data", default=None, help="Validation JSONL for adapter evaluation")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args(argv)

    if args.mode == "adapter":
        if not (args.base_model and args.adapter and args.data):
            print("Error: --mode adapter needs --base-model, --adapter and --data.", file=sys.stderr)
            return 2
        try:
            report = run_adapter_eval(
                base_model=args.base_model,
                adapter_dir=args.adapter,
                data_path=args.data,
                max_length=args.max_length,
                max_samples=args.max_samples,
            )
        except EvaluationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
        return 0

    try:
        config = load_config()
        engine = HeliosEngine(config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.mode == "retrieval":
            report = run_retrieval_eval(engine)
            print("Retrieval evaluation")
            print(json.dumps(report["summary"], indent=2))
            print(f"Report: {report['report_path']}")
            return 0
        if not engine.initialize(load_model=True):
            print(f"Model load failed: {engine.model_error}", file=sys.stderr)
            return 1
        if args.mode == "benchmark":
            report = run_benchmark(engine)
            print("Benchmark (real measurements)")
            print(
                json.dumps(
                    {key: report[key] for key in ("model_id", "backend", "generations", "retrieval", "system")},
                    indent=2,
                )
            )
            print(f"Report: {report['report_path']}")
            return 0
        report = run_generation_eval(engine, limit=args.limit)
        print("Generation evaluation")
        print(json.dumps(report["summary"], indent=2))
        print(f"Report: {report['report_path']}")
        return 0
    except (EvaluationError, InferenceError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
