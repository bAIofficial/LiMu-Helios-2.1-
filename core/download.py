"""Small streaming download helper shared by model and runtime installers."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import httpx

ProgressCallback = Callable[[int, int], None]


class DownloadError(RuntimeError):
    """Raised when a download fails verification or cannot complete."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    timeout_seconds: float = 60.0,
    progress: ProgressCallback | None = None,
    user_agent: str = "LiMu-Helios/2.1",
) -> Path:
    """Download to `<destination>.part`, verify, then move it into place."""
    if not url.lower().startswith(("https://", "http://")):
        raise DownloadError(f"Unsupported URL scheme: {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    if part.exists():
        part.unlink()
    try:
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout_seconds, connect=30.0)) as client:
            with client.stream("GET", url, headers={"User-Agent": user_agent}) as response:
                response.raise_for_status()
                total = expected_size or int(response.headers.get("content-length") or 0)
                downloaded = 0
                with part.open("wb") as handle:
                    for chunk in response.iter_bytes(1024 * 128):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if progress is not None:
                            progress(downloaded, total)
        actual_size = part.stat().st_size
        if expected_size is not None and actual_size != expected_size:
            raise DownloadError(
                f"Size mismatch for {destination.name}: expected {expected_size} bytes, got {actual_size} bytes."
            )
        if expected_sha256:
            actual_hash = sha256_file(part)
            if actual_hash.lower() != expected_sha256.lower():
                raise DownloadError(
                    f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual_hash}."
                )
        os.replace(part, destination)
        return destination
    except httpx.HTTPError as exc:
        if part.exists():
            part.unlink()
        raise DownloadError(f"Download failed for {url}: {exc}") from exc
    except Exception:
        if part.exists():
            part.unlink()
        raise
