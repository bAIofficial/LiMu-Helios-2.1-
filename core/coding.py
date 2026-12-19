"""Code assistant for LiMu Helios 2.1.

The assistant asks the local model for complete runnable code, saves it in
``data/code/`` and can run Python and JavaScript files on this computer.
When a run fails, it sends the real error output back to the model and asks
for a corrected program (a small repair loop).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.engine import ModelNotLoadedError
from core.logging import get_logger

log = get_logger("coding")

CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+.#-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
CODE_TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 8000
MAX_REPAIRS = 2

# language alias -> file extension
EXTENSIONS: dict[str, str] = {
    "python": "py",
    "py": "py",
    "python3": "py",
    "javascript": "js",
    "js": "js",
    "node": "js",
    "typescript": "ts",
    "ts": "ts",
    "html": "html",
    "css": "css",
    "csharp": "cs",
    "c#": "cs",
    "cs": "cs",
    "java": "java",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "go": "go",
    "rust": "rs",
    "rs": "rs",
    "bash": "sh",
    "sh": "sh",
    "shell": "sh",
    "powershell": "ps1",
    "sql": "sql",
    "json": "json",
    "yaml": "yaml",
    "markdown": "md",
    "text": "txt",
    "txt": "txt",
}

LANGUAGE_NAMES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "node": "javascript",
    "c#": "csharp",
    "cs": "csharp",
    "c++": "cpp",
    "rs": "rust",
    "sh": "bash",
    "shell": "bash",
    "ts": "typescript",
}

EXTENSION_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".html": "html",
    ".css": "css",
    ".cs": "csharp",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".go": "go",
    ".rs": "rust",
    ".sh": "bash",
    ".ps1": "powershell",
    ".sql": "sql",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".txt": "text",
}

SYSTEM_PROMPT = """You are Helios Code, the coding assistant of LiMu Helios 2.1. You write real, runnable code.

Rules:
- Reply with exactly one fenced code block. Start it with ``` and the language name, for example ```python. End it with ```.
- Put the complete program inside the block. Do not use placeholders, "...", TODO comments or omitted parts.
- The code must run as a complete file. Read input with input() or use sensible example values.
- For Python, use only the standard library unless the task clearly needs something else.
- Do not use interactive windows, GUIs, sound or long-running servers unless the task asks for them.
- After the closing fence, add at most two short lines that say how to run the program.
"""


class CodingError(RuntimeError):
    """Raised when code generation or execution cannot continue."""


@dataclass
class CodeRunResult:
    exit_code: int | None
    output: str
    seconds: float
    timed_out: bool = False
    runner: str = ""


@dataclass
class CodeResult:
    task: str
    language: str
    code: str
    raw_text: str
    path: Path | None = None
    run: CodeRunResult | None = None
    attempts: int = 0
    repair_notes: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def normalize_language(language: str | None, *, default: str = "python") -> str:
    candidate = (language or "").strip().lower()
    if not candidate:
        return default
    return LANGUAGE_NAMES.get(candidate, candidate)


def extension_for(language: str | None) -> str:
    canonical = normalize_language(language, default="python")
    return EXTENSIONS.get(canonical, EXTENSIONS.get(canonical.replace(" ", ""), "txt"))


def language_for_path(path: Path) -> str:
    return EXTENSION_LANGUAGES.get(path.suffix.lower(), "text")


def extract_code(text: str) -> tuple[str, str]:
    """Extract the code and its language from a model reply.

    Returns (language, code). When there is no fenced block, the whole reply is
    returned as the code with an empty language.
    """
    blocks = CODE_FENCE_RE.findall(text or "")
    if blocks:
        language, code = max(blocks, key=lambda item: len(item[1]))
        return language.strip().lower(), code.rstrip() + "\n"
    cleaned = (text or "").strip()
    # Remove a leading fence label if the model forgot the closing fence.
    cleaned = re.sub(r"^```[A-Za-z0-9_+.#-]*[ \t]*\r?\n?", "", cleaned)
    cleaned = re.sub(r"\r?\n?```$", "", cleaned)
    return "", cleaned.rstrip() + "\n"


def runner_available(language: str) -> str | None:
    """Return the runner description for a language, or None when it cannot run here."""
    canonical = normalize_language(language)
    if canonical == "python":
        return "python"
    if canonical == "javascript":
        return "node" if shutil.which("node") else None
    return None


class CodeAssistant:
    """Write code with the local model, save it, run it and repair failures."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    # ------------------------------------------------------------------ paths
    @property
    def code_dir(self) -> Path:
        return Path(self.engine.config.data_dir) / "code"

    def _slug(self, task: str) -> str:
        words = re.findall(r"[A-Za-z0-9]+", task.lower())
        slug = "-".join(words[:5])[:40].strip("-")
        return slug or "program"

    def _next_path(self, task: str, language: str) -> Path:
        self.code_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        base = f"{self._slug(task)}-{stamp}"
        extension = extension_for(language)
        candidate = self.code_dir / f"{base}.{extension}"
        counter = 2
        while candidate.exists():
            candidate = self.code_dir / f"{base}-{counter}.{extension}"
            counter += 1
        return candidate

    def list_files(self) -> list[Path]:
        if not self.code_dir.is_dir():
            return []
        files = [path for path in self.code_dir.iterdir() if path.is_file() and not path.name.startswith(".")]
        return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)

    def resolve_file(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if candidate.is_absolute():
            return candidate
        in_code_dir = self.code_dir / candidate
        if in_code_dir.exists() or not candidate.exists():
            return in_code_dir
        return candidate

    # ------------------------------------------------------------- generation
    def _params(self, *, repair: bool, max_tokens: int | None) -> dict[str, Any]:
        params = asdict(self.engine.config.generation)
        configured = int(max_tokens or self.engine.config.generation.max_tokens)
        params["max_tokens"] = max(256, configured)
        if repair:
            params["temperature"] = min(0.3, float(params.get("temperature", 0.7)))
        return params

    def _generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        repair: bool = False,
        max_tokens: int | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        backend = self.engine.backend
        if not self.engine.model_loaded or backend is None:
            raise ModelNotLoadedError(
                self.engine.model_error or "No language model is loaded. Install one and use /model switch <id>."
            )
        pieces: list[str] = []
        for token in backend.chat_stream(messages, self._params(repair=repair, max_tokens=max_tokens)):
            if token:
                pieces.append(token)
                if on_token is not None:
                    on_token(token)
        text = "".join(pieces).strip()
        if not text:
            raise CodingError("The language model returned an empty reply.")
        metrics = backend.last_metrics
        metric_data = {
            "completion_tokens": metrics.completion_tokens,
            "seconds": metrics.seconds,
            "tokens_per_second": metrics.tokens_per_second,
            "token_source": metrics.token_source,
        }
        return text, metric_data

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def _user_prompt(self, task: str, language: str | None) -> str:
        lines = [f"Task: {task.strip()}"]
        if language:
            lines.append(f"Use this language: {normalize_language(language)}.")
        lines.append("Reply with one fenced code block that contains the complete program.")
        return "\n".join(lines)

    def generate(
        self,
        task: str,
        language: str | None = None,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> CodeResult:
        if not task.strip():
            raise CodingError("Describe what the code should do.")
        messages = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": self._user_prompt(task, language)},
        ]
        text, metrics = self._generate_text(messages, on_token=on_token)
        fence_language, code = extract_code(text)
        resolved = normalize_language(language or fence_language or "python")
        return CodeResult(
            task=task.strip(),
            language=resolved,
            code=code,
            raw_text=text,
            attempts=1,
            metrics=metrics,
        )

    def create(
        self,
        task: str,
        language: str | None = None,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> CodeResult:
        result = self.generate(task, language, on_token=on_token)
        result.path = self._next_path(result.task, result.language)
        result.path.write_text(result.code, encoding="utf-8")
        log.info("Code saved: %s (%s)", result.path, result.language)
        return result

    # -------------------------------------------------------------- execution
    def build_command(self, path: Path, language: str) -> list[str] | None:
        canonical = normalize_language(language)
        if canonical == "python":
            return [sys.executable, str(path)]
        if canonical == "javascript":
            node = shutil.which("node")
            if node:
                return [node, str(path)]
        return None

    def run_file(
        self, path: Path, language: str | None = None, *, timeout: int = CODE_TIMEOUT_SECONDS
    ) -> CodeRunResult:
        path = Path(path)
        if not path.is_file():
            raise CodingError(f"Code file not found: {path}")
        resolved_language = language or language_for_path(path)
        command = self.build_command(path, resolved_language)
        if command is None:
            raise CodingError(
                f"Cannot run {resolved_language} files here. Running is supported for Python and JavaScript (Node.js)."
            )
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        started = time.perf_counter()
        timed_out = False
        try:
            completed = subprocess.run(
                command,
                cwd=str(path.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                env=env,
                stdin=subprocess.DEVNULL,
            )
            exit_code: int | None = completed.returncode
            output = (completed.stdout or "") + (completed.stderr or "")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            partial = exc.stdout if isinstance(exc.stdout, str) else ""
            error = exc.stderr if isinstance(exc.stderr, str) else ""
            output = f"{partial}{error}"
        seconds = round(time.perf_counter() - started, 3)
        output = output.strip()
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[: MAX_OUTPUT_CHARS - 200] + "\n... (output shortened)"
        if timed_out:
            output = (output + f"\n[Timed out after {timeout} s]").strip()
        return CodeRunResult(
            exit_code=exit_code,
            output=output,
            seconds=seconds,
            timed_out=timed_out,
            runner=Path(command[0]).name,
        )

    def run_and_repair(
        self,
        result: CodeResult,
        *,
        max_repairs: int = MAX_REPAIRS,
        on_event: Callable[[str], None] | None = None,
    ) -> CodeResult:
        """Run the saved file. On failure, ask the model to fix it and run again."""
        if result.path is None:
            raise CodingError("There is no saved code file to run.")
        if runner_available(result.language) is None:
            raise CodingError(
                f"Cannot run {result.language} files here. Running is supported for Python and JavaScript (Node.js)."
            )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": self._user_prompt(result.task, result.language)},
            {"role": "assistant", "content": result.raw_text},
        ]
        run = self.run_file(result.path, result.language)
        result.run = run
        repairs = 0
        while run.exit_code != 0 and repairs < max_repairs:
            repairs += 1
            failure = run.output or ("No error output was printed." if not run.timed_out else "The program timed out.")
            note = f"The first run failed (exit code {run.exit_code}). Asking the model to fix it (attempt {repairs}/{max_repairs}) ..."
            if on_event is not None:
                on_event(note)
            result.repair_notes.append(note)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The code failed when it ran on this computer.\n"
                        f"Exit code: {run.exit_code}\n"
                        f"Output:\n{failure[:4000]}\n\n"
                        "Fix the program. Reply with the complete corrected code in one fenced code block."
                    ),
                }
            )
            text, metrics = self._generate_text(messages, repair=True)
            fence_language, code = extract_code(text)
            language = normalize_language(fence_language or result.language)
            result.raw_text = text
            result.language = language
            result.code = code
            result.metrics = metrics
            result.attempts += 1
            if language != language_for_path(result.path):
                new_path = result.path.with_suffix("." + extension_for(language))
                try:
                    if result.path.exists():
                        result.path.unlink()
                except OSError:
                    pass
                result.path = new_path
            result.path.write_text(result.code, encoding="utf-8")
            messages.append({"role": "assistant", "content": text})
            if runner_available(language) is None:
                raise CodingError(f"The repaired code uses {language}, which cannot run here.")
            run = self.run_file(result.path, language)
            result.run = run
        return result
