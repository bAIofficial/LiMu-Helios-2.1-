"""Performance profiles (Low, Efficient, Max) for LiMu Helios 2.1.

A profile is a named preset that changes the context size, answer length,
retrieval depth and memory use. The active profile is stored in the local
state file so the next start uses the same choice.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFILE_ORDER = ("low", "efficient", "max")
DEFAULT_PROFILE = "efficient"


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    summary: str
    context_length: int
    max_tokens: int
    retrieval_top_k: int
    max_context_chars: int
    max_history_messages: int
    batch_size: int


PROFILES: dict[str, Profile] = {
    "low": Profile(
        id="low",
        name="Low",
        summary="Fastest. Small context and short answers. Uses the least memory.",
        context_length=2048,
        max_tokens=512,
        retrieval_top_k=3,
        max_context_chars=3000,
        max_history_messages=6,
        batch_size=256,
    ),
    "efficient": Profile(
        id="efficient",
        name="Efficient",
        summary="Balanced default. Good quality with moderate memory.",
        context_length=4096,
        max_tokens=1024,
        retrieval_top_k=5,
        max_context_chars=6000,
        max_history_messages=12,
        batch_size=512,
    ),
    "max": Profile(
        id="max",
        name="Max",
        summary="Best quality. Long context and long answers. Uses the most memory.",
        context_length=8192,
        max_tokens=2048,
        retrieval_top_k=8,
        max_context_chars=10000,
        max_history_messages=20,
        batch_size=512,
    ),
}


def normalize_profile_id(value: str | None) -> str:
    """Return a valid profile id. Raise ValueError for an unknown name."""
    candidate = (value or "").strip().lower()
    if candidate in PROFILES:
        return candidate
    known = ", ".join(PROFILE_ORDER)
    raise ValueError(f"Unknown profile '{value}'. Choose one of: {known}.")


def get_profile(profile_id: str) -> Profile:
    return PROFILES[normalize_profile_id(profile_id)]


def profile_settings(profile_id: str) -> list[tuple[str, Any]]:
    """Human-readable list of the settings a profile changes."""
    profile = get_profile(profile_id)
    return [
        ("model.context_length", profile.context_length),
        ("generation.max_tokens", profile.max_tokens),
        ("retrieval.top_k", profile.retrieval_top_k),
        ("retrieval.max_context_chars", profile.max_context_chars),
        ("memory.max_history_messages", profile.max_history_messages),
        ("model.batch_size", profile.batch_size),
    ]


def apply_profile(config: Any, profile_id: str, *, state_file: Path | None = None, persist: bool = True) -> Profile:
    """Apply a profile to an AppConfig-like object and optionally save the choice."""
    profile = get_profile(profile_id)
    config.profile = profile.id
    config.model.context_length = profile.context_length
    config.model.batch_size = profile.batch_size
    config.generation.max_tokens = profile.max_tokens
    config.retrieval.top_k = profile.retrieval_top_k
    config.retrieval.max_context_chars = profile.max_context_chars
    config.memory.max_history_messages = profile.max_history_messages
    if persist:
        target = state_file or getattr(config, "state_file", None)
        if target is not None:
            save_profile_id(Path(target), profile.id)
    return profile


def saved_profile_id(state_file: Path) -> str | None:
    """Read the saved profile id from the local state file, if it is valid."""
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("profile")
    if isinstance(value, str) and value in PROFILES:
        return value
    return None


def save_profile_id(state_file: Path, profile_id: str) -> None:
    """Save the profile id in the local state file without removing other keys."""
    profile = get_profile(profile_id)
    state: dict[str, Any] = {}
    if state_file.is_file():
        try:
            loaded = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state = loaded
        except (OSError, json.JSONDecodeError):
            state = {}
    state["profile"] = profile.id
    state_file.parent.mkdir(parents=True, exist_ok=True)
    temp = state_file.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(temp, state_file)


def activate_profile(engine: Any, profile_id: str) -> tuple[Profile, bool | None]:
    """Apply a profile to a running engine and reload the model when it is loaded.

    Returns the profile and the reload result (True/False), or None when no
    model was loaded and no reload was needed.
    """
    profile = apply_profile(engine.config, profile_id, state_file=engine.config.state_file)
    reloaded: bool | None = None
    if engine.model_loaded:
        engine.unload_model()
        reloaded = bool(engine.load_model())
    return profile, reloaded
