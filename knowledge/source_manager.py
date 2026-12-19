"""Load and validate knowledge and update source definitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from knowledge.document_loader import DEFAULT_LICENSE

UPDATE_TYPES = {"wikipedia", "feed"}


class SourceError(RuntimeError):
    """Raised when a source definition file is invalid."""


@dataclass
class SourceDefinition:
    id: str
    name: str
    type: str
    url: str
    license: str
    category: str
    description: str = ""
    license_url: str = ""
    enabled_default: bool = True
    max_items: int | None = None
    query: str = ""
    path: str = ""

    def default_metadata(self) -> dict[str, Any]:
        return {
            "source_name": self.name,
            "license": self.license,
            "category": self.category,
            "url": self.url if self.type != "local" else "",
        }


def _validate_http_url(url: str, label: str) -> str:
    if not url or any(ch in url for ch in ("\r", "\n", "\x00")):
        raise SourceError(f"{label}: URL is missing or contains control characters.")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SourceError(f"{label}: URL must use http or https.")
    if parsed.username or parsed.password:
        raise SourceError(f"{label}: URL must not contain credentials.")
    return url


class SourceManager:
    """Reads datasets/sources.json. Missing optional fields get safe defaults."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._update_sources, self._local_sources = self._load()

    def _load(self) -> tuple[list[SourceDefinition], list[SourceDefinition]]:
        if not self.path.is_file():
            return [], []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SourceError(f"Cannot read source definitions {self.path}: {exc}") from exc
        if not isinstance(data, dict):
            raise SourceError("sources.json must contain a JSON object.")
        update = self._parse_list(data.get("update_sources", []), "update_sources", for_update=True)
        local = self._parse_list(data.get("local_sources", []), "local_sources", for_update=False)
        return update, local

    def _parse_list(self, raw: Any, section: str, *, for_update: bool) -> list[SourceDefinition]:
        if not isinstance(raw, list):
            raise SourceError(f"'{section}' must be a list.")
        result: list[SourceDefinition] = []
        seen: set[str] = set()
        for index, item in enumerate(raw):
            label = f"{section}[{index}]"
            if not isinstance(item, dict):
                raise SourceError(f"{label} must be an object.")
            for field in ("id", "name", "type", "license", "category"):
                if not str(item.get(field, "")).strip():
                    raise SourceError(f"{label} is missing '{field}'.")
            source_id = str(item["id"]).strip()
            if source_id in seen:
                raise SourceError(f"Duplicate source id: {source_id}")
            seen.add(source_id)
            source_type = str(item["type"]).strip().lower()
            if for_update and source_type not in UPDATE_TYPES:
                raise SourceError(f"{label}: update source type must be one of {sorted(UPDATE_TYPES)}.")
            url = str(item.get("url", "")).strip()
            path = str(item.get("path", "")).strip()
            if for_update:
                url = _validate_http_url(url, label)
            elif source_type == "local":
                if not path or Path(path).is_absolute() or ".." in Path(path).parts:
                    raise SourceError(f"{label}: local source path must be relative and stay inside the project.")
            license_url = str(item.get("license_url", "")).strip()
            if license_url:
                _validate_http_url(license_url, f"{label}.license_url")
            max_items = item.get("max_items")
            if max_items is not None and (not isinstance(max_items, int) or max_items < 1):
                raise SourceError(f"{label}.max_items must be a positive integer.")
            result.append(
                SourceDefinition(
                    id=source_id,
                    name=str(item["name"]).strip(),
                    type=source_type,
                    url=url,
                    license=str(item["license"]).strip(),
                    category=str(item["category"]).strip(),
                    description=str(item.get("description", "")).strip(),
                    license_url=license_url,
                    enabled_default=bool(item.get("enabled_default", True)),
                    max_items=max_items,
                    query=str(item.get("query", "")).strip(),
                    path=path,
                )
            )
        return result

    def update_sources(self) -> list[SourceDefinition]:
        return list(self._update_sources)

    def local_sources(self) -> list[SourceDefinition]:
        return list(self._local_sources)

    def get_update_source(self, source_id: str) -> SourceDefinition:
        for source in self._update_sources:
            if source.id == source_id:
                return source
        known = ", ".join(source.id for source in self._update_sources) or "(none)"
        raise SourceError(f"Unknown update source '{source_id}'. Available: {known}")

    def get_local_source(self, source_id: str) -> SourceDefinition:
        for source in self._local_sources:
            if source.id == source_id:
                return source
        known = ", ".join(source.id for source in self._local_sources) or "(none)"
        raise SourceError(f"Unknown local source '{source_id}'. Available: {known}")

    def default_license(self) -> str:
        return DEFAULT_LICENSE
