"""Local llama.cpp server backend with streaming chat completions."""

from __future__ import annotations

import atexit
import json
import platform
import re
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from core.logging import get_logger

log = get_logger("inference")


class InferenceError(RuntimeError):
    """Raised when the local inference server cannot start or generate."""


@dataclass
class GenerationMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    tokens_per_second: float = 0.0
    token_source: str = "chunks"
    first_token_seconds: float | None = None


@dataclass
class BackendInfo:
    loaded: bool
    backend: str
    executable: str | None
    model_path: str | None
    port: int | None
    context_length: int | None
    gpu_layers_requested: int
    gpu_layers_loaded: int | None
    gpu_layers_total: int | None
    gpu_model_buffer_mb: float | None
    load_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_free_port(host: str, preferred: int, attempts: int = 25) -> int:
    for offset in range(attempts):
        port = preferred + offset
        if port > 65535:
            break
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise InferenceError(f"No free local port found near {preferred}.")


def _tail(path: Path, lines: int = 30) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(server log is not available)"
    return "\n".join(content[-lines:])


class LlamaServerBackend:
    """Runs llama-server on loopback and talks to its OpenAI-compatible API."""

    def __init__(
        self,
        *,
        executable: Path,
        backend: str,
        model_path: Path,
        context_length: int,
        gpu_layers: int,
        threads: int,
        batch_size: int,
        flash_attention: bool,
        host: str = "127.0.0.1",
        preferred_port: int = 8090,
        startup_timeout_seconds: int = 240,
        generation_timeout_seconds: int = 600,
        log_path: Path,
    ) -> None:
        self.executable = executable
        self.backend = backend
        self.model_path = model_path
        self.context_length = context_length
        self.gpu_layers = gpu_layers
        self.threads = threads
        self.batch_size = batch_size
        self.flash_attention = flash_attention
        self.host = host
        self.preferred_port = preferred_port
        self.startup_timeout_seconds = startup_timeout_seconds
        self.generation_timeout_seconds = generation_timeout_seconds
        self.log_path = log_path
        self.port: int | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self._load_seconds: float | None = None
        self._gpu_layers_loaded: int | None = None
        self._gpu_layers_total: int | None = None
        self._gpu_model_buffer_mb: float | None = None
        self.last_metrics = GenerationMetrics()
        atexit.register(self.unload)

    @property
    def loaded(self) -> bool:
        return self._process is not None and self._process.poll() is None and self.port is not None

    def _base_url(self) -> str:
        if self.port is None:
            raise InferenceError("Inference server is not running.")
        return f"http://{self.host}:{self.port}"

    def _build_command(self, port: int) -> list[str]:
        command = [
            str(self.executable),
            "-m",
            str(self.model_path),
            "--host",
            self.host,
            "--port",
            str(port),
            "-c",
            str(self.context_length),
            "-ngl",
            str(self.gpu_layers),
            "-t",
            str(self.threads),
            "-b",
            str(self.batch_size),
            "-ub",
            str(self.batch_size),
            "--parallel",
            "1",
            "--alias",
            "helios",
            "--jinja",
            "--no-webui",
            "-lv",
            "4",
        ]
        if self.flash_attention:
            command.extend(["-fa", "on"])
        return command

    def load(self) -> None:
        if self.loaded:
            return
        if not self.executable.is_file():
            raise InferenceError(
                f"llama-server executable not found: {self.executable}. Run: python scripts/setup_runtime.py"
            )
        if not self.model_path.is_file():
            raise InferenceError(f"Model file not found: {self.model_path}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        port = find_free_port(self.host, self.preferred_port)
        self.port = port
        command = self._build_command(port)
        creationflags = 0
        popen_kwargs: dict[str, Any] = {}
        if platform.system() == "Windows":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            popen_kwargs["start_new_session"] = True
        self._log_handle = self.log_path.open("w", encoding="utf-8", errors="replace")
        self._log_handle.write("Command: " + " ".join(command) + "\n")
        self._log_handle.flush()
        started = time.perf_counter()
        log.info("Starting llama-server backend=%s port=%s gpu_layers=%s", self.backend, port, self.gpu_layers)
        try:
            self._process = subprocess.Popen(
                command,
                cwd=str(self.executable.parent),
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
                **popen_kwargs,
            )
        except OSError as exc:
            self._close_log()
            raise InferenceError(f"Cannot start llama-server: {exc}") from exc

        deadline = time.monotonic() + self.startup_timeout_seconds
        last_error = "server did not answer /health"
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(5.0, connect=2.0)) as client:
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    code = self._process.returncode
                    details = _tail(self.log_path)
                    self._cleanup_process()
                    raise InferenceError(
                        f"llama-server exited during startup with code {code}.\n"
                        f"Log: {self.log_path}\nLast lines:\n{details}"
                    )
                try:
                    response = client.get(f"http://{self.host}:{port}/health")
                    if response.status_code == 200:
                        try:
                            payload = response.json()
                        except ValueError:
                            payload = {}
                        if payload.get("status", "ok") in {"ok", "no slot available"}:
                            last_error = ""
                            break
                        last_error = str(payload)
                    else:
                        last_error = f"HTTP {response.status_code}"
                except httpx.HTTPError as exc:
                    last_error = str(exc)
                time.sleep(0.4)

        if last_error:
            self.unload()
            raise InferenceError(
                f"llama-server did not become ready within {self.startup_timeout_seconds}s ({last_error}).\n"
                f"Log: {self.log_path}\nLast lines:\n{_tail(self.log_path)}"
            )

        self._load_seconds = time.perf_counter() - started
        self._parse_startup_log()
        log.info("llama-server ready in %.2fs (backend=%s)", self._load_seconds, self.backend)

    def _parse_startup_log(self) -> None:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        match = re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU", text)
        if match:
            self._gpu_layers_loaded = int(match.group(1))
            self._gpu_layers_total = int(match.group(2))
        buffer_match = re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+)\s*MiB", text)
        if buffer_match:
            self._gpu_model_buffer_mb = float(buffer_match.group(1))

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def _cleanup_process(self) -> None:
        process = self._process
        self._process = None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        self._close_log()

    def unload(self) -> None:
        if self._process is not None:
            log.info("Stopping llama-server on port %s", self.port)
        self._cleanup_process()
        self.port = None
        self._load_seconds = None
        self._gpu_layers_loaded = None
        self._gpu_layers_total = None
        self._gpu_model_buffer_mb = None

    def info(self) -> BackendInfo:
        return BackendInfo(
            loaded=self.loaded,
            backend=self.backend,
            executable=str(self.executable),
            model_path=str(self.model_path),
            port=self.port,
            context_length=self.context_length if self.loaded else None,
            gpu_layers_requested=self.gpu_layers,
            gpu_layers_loaded=self._gpu_layers_loaded,
            gpu_layers_total=self._gpu_layers_total,
            gpu_model_buffer_mb=self._gpu_model_buffer_mb,
            load_seconds=self._load_seconds,
        )

    def health(self) -> bool:
        if not self.loaded:
            return False
        try:
            response = httpx.get(f"{self._base_url()}/health", timeout=3.0, trust_env=False)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def chat_stream(self, messages: list[dict[str, str]], params: dict[str, Any]) -> Iterator[str]:
        """Yield generated text pieces from the local server."""
        if not self.loaded:
            raise InferenceError("The language model is not loaded.")
        payload: dict[str, Any] = {
            "model": "helios",
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": int(params.get("max_tokens", 1024)),
            "temperature": float(params.get("temperature", 0.7)),
            "top_p": float(params.get("top_p", 0.9)),
            "top_k": int(params.get("top_k", 40)),
            "repeat_penalty": float(params.get("repeat_penalty", 1.1)),
        }
        seed = int(params.get("seed", -1))
        if seed >= 0:
            payload["seed"] = seed

        started = time.perf_counter()
        pieces = 0
        prompt_tokens = 0
        completion_tokens = 0
        token_source = "chunks"
        first_token_seconds: float | None = None
        timeout = httpx.Timeout(self.generation_timeout_seconds, connect=10.0)
        try:
            with httpx.Client(trust_env=False, timeout=timeout) as client:
                with client.stream("POST", f"{self._base_url()}/v1/chat/completions", json=payload) as response:
                    if response.status_code != 200:
                        body = response.read().decode("utf-8", errors="replace")[:1200]
                        raise InferenceError(f"Local inference server returned HTTP {response.status_code}: {body}")
                    for raw_line in response.iter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError as exc:
                            raise InferenceError(f"Invalid stream chunk from llama-server: {data[:200]}") from exc
                        if "error" in chunk:
                            raise InferenceError(f"llama-server error: {chunk['error']}")
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                            if usage.get("completion_tokens"):
                                completion_tokens = int(usage["completion_tokens"])
                                token_source = "usage"
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            if first_token_seconds is None:
                                first_token_seconds = time.perf_counter() - started
                            pieces += 1
                            yield str(text)
        except httpx.TimeoutException as exc:
            raise InferenceError(
                f"Generation timed out after {self.generation_timeout_seconds}s. "
                "Lower generation.max_tokens or raise server.generation_timeout_seconds."
            ) from exc
        except httpx.HTTPError as exc:
            raise InferenceError(f"Connection to the local inference server failed: {exc}") from exc
        finally:
            elapsed = max(time.perf_counter() - started, 1e-6)
            tokens = completion_tokens if completion_tokens else pieces
            self.last_metrics = GenerationMetrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=tokens,
                seconds=elapsed,
                tokens_per_second=tokens / elapsed,
                token_source=token_source,
                first_token_seconds=round(first_token_seconds, 4) if first_token_seconds is not None else None,
            )

    def chat(self, messages: list[dict[str, str]], params: dict[str, Any]) -> str:
        return "".join(self.chat_stream(messages, params))
