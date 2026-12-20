"""Configuration loading and validation for LiMu Helios 2.1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from core.profiles import DEFAULT_PROFILE, PROFILES, apply_profile

# Local-first defaults: do not send Hugging Face Hub telemetry or show symlink warnings.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

os.environ.setdefault("DO_NOT_TRACK", "1")

APP_NAME = "LiMu Helios"
VERSION = "2.1.0"
TAGLINE = "Independent Intelligence. Local Knowledge. Open Development."
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Raised when configuration is missing or invalid."""


@dataclass
class ModelConfig:
    active: str = "qwen2.5-1.5b-instruct-q4_k_m"
    context_length: int = 4096
    gpu_layers: str | int = "auto"
    threads: int | None = None
    batch_size: int = 512
    flash_attention: bool = True


@dataclass
class GenerationConfig:
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    max_tokens: int = 1024
    seed: int = -1


@dataclass
class HeliosRuntimeConfig:
    # "helios" = trained from-scratch Helios checkpoint via PyTorch; "llama" = Qwen GGUF models via llama.cpp.
    runtime: str = "helios"
    checkpoint: str = "models/helios/runs/prototype/checkpoints/step-015000"
    tokenizer: str = "models/helios/tokenizer.json"
    device: str = "auto"


@dataclass
class EmbeddingConfig:
    model: str = "BAAI/bge-small-en-v1.5"
    dimension: int = 384
    batch_size: int = 32
    cache_dir: Path = PROJECT_ROOT / "data" / "models" / "embeddings"


@dataclass
class RetrievalConfig:
    enabled: bool = True
    top_k: int = 5
    candidate_k: int = 30
    semantic_weight: float = 0.65
    keyword_weight: float = 0.35
    min_score: float = 0.0
    chunk_size: int = 900
    chunk_overlap: int = 150
    max_context_chars: int = 6000


@dataclass
class MemoryConfig:
    enabled: bool = True
    max_history_messages: int = 12
    search_limit: int = 10


@dataclass
class ServerConfig:
    backend: str = "auto"
    host: str = "127.0.0.1"
    port: int = 8090
    startup_timeout_seconds: int = 240
    generation_timeout_seconds: int = 600
    llama_version: str = "b13525"


@dataclass
class InternetConfig:
    enabled: bool = False
    request_timeout_seconds: int = 30
    max_items_per_source: int = 5
    max_age_days: int = 30
    user_agent: str = "LiMu-Helios/2.1 (local research assistant)"


@dataclass
class UIConfig:
    stream: bool = True
    show_sources: bool = True
    color: bool = True
    max_source_preview_chars: int = 240


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: Path = PROJECT_ROOT / "data" / "logs" / "helios.log"


@dataclass
class AppConfig:
    root: Path
    config_path: Path
    models_dir: Path
    runtime_dir: Path
    data_dir: Path
    datasets_dir: Path
    registry_path: Path
    memory_db: Path
    knowledge_db: Path
    state_file: Path
    logs_dir: Path
    backups_dir: Path
    exports_dir: Path
    reports_dir: Path
    training_output_dir: Path
    user_overrides_path: Path
    developer_mode: bool
    profile: str
    model: ModelConfig
    helios: HeliosRuntimeConfig
    generation: GenerationConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    memory: MemoryConfig
    server: ServerConfig
    internet: InternetConfig
    ui: UIConfig
    logging: LoggingConfig

    def ensure_directories(self) -> None:
        """Create the local directories the application writes to."""
        for path in (
            self.models_dir,
            self.runtime_dir,
            self.data_dir,
            self.logs_dir,
            self.backups_dir,
            self.exports_dir,
            self.reports_dir,
            self.training_output_dir,
            self.embedding.cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration section '{name}' must be a mapping.")
    return value


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise ConfigError(f"Setting '{name}' must be true or false.")


def _ensure_loopback(host: str) -> str:
    allowed = {"127.0.0.1", "localhost", "::1"}
    if host not in allowed:
        raise ConfigError(
            "server.host must be a loopback address (127.0.0.1, localhost or ::1). "
            "The local inference server is not exposed to the network."
        )
    return "127.0.0.1"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return _parse_bool(raw, name)


def load_config(
    config_path: str | Path | None = None,
    *,
    root: str | Path | None = None,
    use_env: bool = True,
) -> AppConfig:
    """Load YAML configuration, apply environment overrides, and validate it."""
    project_root = Path(root).resolve() if root is not None else PROJECT_ROOT
    if use_env:
        load_dotenv(project_root / ".env", override=False)

    selected = config_path or os.environ.get("HELIOS_CONFIG") or (project_root / "config" / "config.yaml")
    path = Path(selected)
    if not path.is_absolute():
        path = project_root / path
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level configuration in {path} must be a mapping.")

    paths = _require_mapping(raw.get("paths"), "paths")
    model_raw = _require_mapping(raw.get("model"), "model")
    helios_raw = _require_mapping(raw.get("helios"), "helios")
    server_raw = _require_mapping(raw.get("server"), "server")
    generation_raw = _require_mapping(raw.get("generation"), "generation")
    embedding_raw = _require_mapping(raw.get("embedding"), "embedding")
    retrieval_raw = _require_mapping(raw.get("retrieval"), "retrieval")
    memory_raw = _require_mapping(raw.get("memory"), "memory")
    internet_raw = _require_mapping(raw.get("internet"), "internet")
    ui_raw = _require_mapping(raw.get("ui"), "ui")
    logging_raw = _require_mapping(raw.get("logging"), "logging")

    def resolve(value: Any, default: str | Path) -> Path:
        candidate = Path(str(value if value is not None else default))
        return candidate if candidate.is_absolute() else (project_root / candidate)

    data_dir = resolve(os.environ.get("HELIOS_DATA_DIR", paths.get("data_dir", "data")), "data")
    models_dir = resolve(os.environ.get("HELIOS_MODELS_DIR", paths.get("models_dir", "models")), "models")
    runtime_dir = resolve(os.environ.get("HELIOS_RUNTIME_DIR", paths.get("runtime_dir", "runtime")), "runtime")
    datasets_dir = resolve(paths.get("datasets_dir", "datasets"), "datasets")

    model = ModelConfig(
        active=str(model_raw.get("active", ModelConfig.active)),
        context_length=int(model_raw.get("context_length", 4096)),
        gpu_layers=model_raw.get("gpu_layers", "auto"),
        threads=model_raw.get("threads"),
        batch_size=int(model_raw.get("batch_size", 512)),
        flash_attention=_parse_bool(model_raw.get("flash_attention", True), "model.flash_attention"),
    )
    if "HELIOS_THREADS" in os.environ and os.environ["HELIOS_THREADS"].strip():
        model.threads = int(os.environ["HELIOS_THREADS"])
    if model.threads is not None:
        model.threads = int(model.threads)
    if not (512 <= model.context_length <= 32768):
        raise ConfigError("model.context_length must be between 512 and 32768.")
    if model.threads is not None and not (1 <= model.threads <= 256):
        raise ConfigError("model.threads must be between 1 and 256.")
    if not (1 <= model.batch_size <= 8192):
        raise ConfigError("model.batch_size must be between 1 and 8192.")
    if not (model.gpu_layers == "auto" or (isinstance(model.gpu_layers, int) and 0 <= model.gpu_layers <= 1000)):
        raise ConfigError("model.gpu_layers must be 'auto' or an integer between 0 and 1000.")

    generation = GenerationConfig(
        temperature=float(generation_raw.get("temperature", 0.7)),
        top_p=float(generation_raw.get("top_p", 0.9)),
        top_k=int(generation_raw.get("top_k", 40)),
        repeat_penalty=float(generation_raw.get("repeat_penalty", 1.1)),
        max_tokens=int(generation_raw.get("max_tokens", 1024)),
        seed=int(generation_raw.get("seed", -1)),
    )
    if not (0.0 <= generation.temperature <= 2.0):
        raise ConfigError("generation.temperature must be between 0.0 and 2.0.")
    if not (0.0 < generation.top_p <= 1.0):
        raise ConfigError("generation.top_p must be in (0.0, 1.0].")
    if generation.top_k < 0 or generation.repeat_penalty <= 0 or generation.max_tokens < 1:
        raise ConfigError("generation.top_k, repeat_penalty and max_tokens must be positive.")
    if not (1 <= generation.max_tokens <= 8192):
        raise ConfigError("generation.max_tokens must be between 1 and 8192.")

    embedding = EmbeddingConfig(
        model=str(embedding_raw.get("model", "BAAI/bge-small-en-v1.5")),
        dimension=int(embedding_raw.get("dimension", 384)),
        batch_size=int(embedding_raw.get("batch_size", 32)),
        cache_dir=data_dir / "models" / "embeddings",
    )
    if embedding.dimension < 8 or embedding.batch_size < 1:
        raise ConfigError("embedding.dimension and embedding.batch_size must be positive.")

    retrieval = RetrievalConfig(
        enabled=_parse_bool(retrieval_raw.get("enabled", True), "retrieval.enabled"),
        top_k=int(retrieval_raw.get("top_k", 5)),
        candidate_k=int(retrieval_raw.get("candidate_k", 30)),
        semantic_weight=float(retrieval_raw.get("semantic_weight", 0.65)),
        keyword_weight=float(retrieval_raw.get("keyword_weight", 0.35)),
        min_score=float(retrieval_raw.get("min_score", 0.0)),
        chunk_size=int(retrieval_raw.get("chunk_size", 900)),
        chunk_overlap=int(retrieval_raw.get("chunk_overlap", 150)),
        max_context_chars=int(retrieval_raw.get("max_context_chars", 6000)),
    )
    if retrieval.top_k < 1 or retrieval.candidate_k < retrieval.top_k:
        raise ConfigError("retrieval.candidate_k must be >= retrieval.top_k >= 1.")
    if retrieval.semantic_weight < 0 or retrieval.keyword_weight < 0:
        raise ConfigError("Retrieval weights must be non-negative.")
    if retrieval.semantic_weight + retrieval.keyword_weight <= 0:
        raise ConfigError("At least one retrieval weight must be positive.")
    if not (100 <= retrieval.chunk_size <= 20000) or not (0 <= retrieval.chunk_overlap < retrieval.chunk_size):
        raise ConfigError("retrieval.chunk_size must be 100-20000 and chunk_overlap must be smaller than chunk_size.")
    if retrieval.max_context_chars < 500:
        raise ConfigError("retrieval.max_context_chars must be at least 500.")

    memory = MemoryConfig(
        enabled=_parse_bool(memory_raw.get("enabled", True), "memory.enabled"),
        max_history_messages=int(memory_raw.get("max_history_messages", 12)),
        search_limit=int(memory_raw.get("search_limit", 10)),
    )
    if memory.max_history_messages < 0 or memory.search_limit < 1:
        raise ConfigError("memory.max_history_messages must be >= 0 and search_limit >= 1.")

    server = ServerConfig(
        backend=str(server_raw.get("backend", "auto")).lower(),
        host=_ensure_loopback(str(server_raw.get("host", "127.0.0.1"))),
        port=int(os.environ.get("HELIOS_PORT", server_raw.get("port", 8090))),
        startup_timeout_seconds=int(server_raw.get("startup_timeout_seconds", 240)),
        generation_timeout_seconds=int(server_raw.get("generation_timeout_seconds", 600)),
        llama_version=str(server_raw.get("llama_version", "b13525")),
    )
    if server.backend not in {"auto", "cuda", "cpu"}:
        raise ConfigError("server.backend must be auto, cuda or cpu.")
    if not (1024 <= server.port <= 65535):
        raise ConfigError("server.port must be between 1024 and 65535.")
    if server.startup_timeout_seconds < 10 or server.generation_timeout_seconds < 10:
        raise ConfigError("Server timeouts must be at least 10 seconds.")

    internet_default = _parse_bool(internet_raw.get("enabled", False), "internet.enabled")
    internet = InternetConfig(
        enabled=_env_bool("HELIOS_INTERNET_ENABLED", internet_default),
        request_timeout_seconds=int(internet_raw.get("request_timeout_seconds", 30)),
        max_items_per_source=int(internet_raw.get("max_items_per_source", 5)),
        max_age_days=int(internet_raw.get("max_age_days", 30)),
        user_agent=str(internet_raw.get("user_agent", InternetConfig.user_agent)),
    )
    if internet.request_timeout_seconds < 1 or internet.max_items_per_source < 1 or internet.max_age_days < 0:
        raise ConfigError("internet settings must be positive.")

    ui = UIConfig(
        stream=_parse_bool(ui_raw.get("stream", True), "ui.stream"),
        show_sources=_parse_bool(ui_raw.get("show_sources", True), "ui.show_sources"),
        color=_parse_bool(ui_raw.get("color", True), "ui.color"),
        max_source_preview_chars=int(ui_raw.get("max_source_preview_chars", 240)),
    )

    log_level = str(os.environ.get("HELIOS_LOG_LEVEL", logging_raw.get("level", "INFO"))).upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError("logging.level must be DEBUG, INFO, WARNING, ERROR or CRITICAL.")
    logging_config = LoggingConfig(
        level=log_level,
        file=resolve(logging_raw.get("file", "data/logs/helios.log"), "data/logs/helios.log")
        if not os.environ.get("HELIOS_DATA_DIR")
        else data_dir / "logs" / "helios.log",
    )

    runtime_name = str(os.environ.get("HELIOS_RUNTIME") or helios_raw.get("runtime", "helios")).strip().lower()
    if runtime_name not in {"llama", "helios"}:
        raise ConfigError("helios.runtime must be 'llama' or 'helios'.")
    device_name = str(helios_raw.get("device", "auto")).strip().lower()
    if device_name not in {"auto", "cpu", "cuda"}:
        raise ConfigError("helios.device must be auto, cpu or cuda.")
    helios_config = HeliosRuntimeConfig(
        runtime=runtime_name,
        checkpoint=str(helios_raw.get("checkpoint", HeliosRuntimeConfig.checkpoint)),
        tokenizer=str(helios_raw.get("tokenizer", HeliosRuntimeConfig.tokenizer)),
        device=device_name,
    )

    profile_name = str(os.environ.get("HELIOS_PROFILE") or raw.get("profile") or DEFAULT_PROFILE).strip().lower()
    if profile_name not in PROFILES:
        raise ConfigError(f"profile must be one of: {', '.join(PROFILES)}.")

    config = AppConfig(
        root=project_root,
        config_path=path,
        models_dir=models_dir,
        runtime_dir=runtime_dir,
        data_dir=data_dir,
        datasets_dir=datasets_dir,
        registry_path=project_root / "models" / "registry.json",
        memory_db=data_dir / "helios.db",
        knowledge_db=data_dir / "knowledge.db",
        state_file=data_dir / "state.json",
        logs_dir=data_dir / "logs",
        backups_dir=data_dir / "backups",
        exports_dir=data_dir / "exports",
        reports_dir=data_dir / "reports",
        training_output_dir=models_dir / "finetuned",
        user_overrides_path=project_root / "config" / "user.yaml",
        developer_mode=_parse_bool(raw.get("developer_mode", False), "developer_mode"),
        profile=profile_name,
        model=model,
        helios=helios_config,
        generation=generation,
        embedding=embedding,
        retrieval=retrieval,
        memory=memory,
        server=server,
        internet=internet,
        ui=ui,
        logging=logging_config,
    )
    # The profile preset controls context size, answer length, retrieval depth and memory.
    apply_profile(config, profile_name, persist=False)
    return config
