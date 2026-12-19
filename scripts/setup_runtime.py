"""Download the pinned llama.cpp server runtime (CPU and optional CUDA).

Usage:
    python scripts/setup_runtime.py                # CPU + CUDA when an NVIDIA GPU exists
    python scripts/setup_runtime.py --variant cpu
    python scripts/setup_runtime.py --variant cuda --force
"""

from __future__ import annotations

import argparse
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from core.configuration import ConfigError, load_config  # noqa: E402
from core.download import DownloadError, download_file  # noqa: E402
from core.hardware import detect_hardware, server_executable_name  # noqa: E402

REPO = "ggml-org/llama.cpp"
CUDA_VERSION = "13.5"


def _platform_assets(tag: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return (cpu_assets, cuda_assets) by exact release asset name."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Windows" and machine in {"amd64", "x86_64"}:
        cpu = {f"llama-{tag}-bin-win-cpu-x64.zip": "cpu"}
        cuda = {
            f"llama-{tag}-bin-win-cuda-{CUDA_VERSION}-x64.zip": "cuda",
            f"cudart-llama-bin-win-cuda-{CUDA_VERSION}-x64.zip": "cuda",
        }
    elif system == "Linux" and machine in {"x86_64", "amd64"}:
        cpu = {f"llama-{tag}-bin-ubuntu-x64.tar.gz": "cpu"}
        cuda = {
            f"llama-{tag}-bin-ubuntu-cuda-{CUDA_VERSION}-x64.tar.gz": "cuda",
            f"cudart-llama-{tag}-bin-ubuntu-cuda-{CUDA_VERSION}-x64.tar.gz": "cuda",
        }
    else:
        raise RuntimeError(
            f"Automatic runtime download is not available for {system} {machine}. "
            "Build llama.cpp manually and place llama-server in runtime/llama/cpu or runtime/llama/cuda."
        )
    return cpu, cuda


def _fetch_release_assets(tag: str) -> dict[str, dict[str, object]]:
    url = f"https://api.github.com/repos/{REPO}/releases/tags/{tag}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "LiMu-Helios-runtime-installer"}
    try:
        response = httpx.get(url, headers=headers, timeout=30.0, follow_redirects=True)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(f"Cannot read llama.cpp release metadata for {tag}: {exc}") from exc
    assets: dict[str, dict[str, object]] = {}
    for item in payload.get("assets", []):
        name = str(item.get("name", ""))
        assets[name] = {"size": int(item.get("size", 0)), "url": str(item.get("browser_download_url", ""))}
    return assets


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    resolved_dest = destination.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                target = (destination / info.filename).resolve()
                if target != resolved_dest and resolved_dest not in target.parents:
                    raise RuntimeError(f"Refusing unsafe archive path: {info.filename}")
            bundle.extractall(destination)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as bundle:
            members = []
            for member in bundle.getmembers():
                target = (destination / member.name).resolve()
                if target != resolved_dest and resolved_dest not in target.parents:
                    raise RuntimeError(f"Refusing unsafe archive path: {member.name}")
                if member.issym() or member.islnk() or member.isdev():
                    continue
                members.append(member)
            bundle.extractall(destination, members=members)
        return
    raise RuntimeError(f"Unsupported archive format: {archive.name}")


def _flatten_staging(staging: Path, target: Path) -> Path:
    executable_name = server_executable_name()
    found = list(staging.rglob(executable_name))
    if not found:
        raise RuntimeError(f"{executable_name} was not found in the downloaded archive.")
    source_dir = found[0].parent
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        shutil.move(str(item), str(target / item.name))
    executable = target / executable_name
    if platform.system() != "Windows":
        executable.chmod(executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return executable


def _download_with_progress(url: str, destination: Path, expected_size: int) -> None:
    state = {"last": -1}

    def progress(done: int, total: int) -> None:
        total = total or expected_size or 0
        percent = int(done * 100 / total) if total else 0
        bucket = percent // 10
        if bucket != state["last"] or done == total:
            state["last"] = bucket
            print(f"    {percent:3d}%  {done / (1024 * 1024):7.1f} / {total / (1024 * 1024):.1f} MB", flush=True)

    destination.parent.mkdir(parents=True, exist_ok=True)
    download_file(url, destination, expected_size=expected_size or None, progress=progress)


def _install_variant(target: Path, archives: list[tuple[str, dict[str, Any]]], downloads: Path) -> bool:
    executable_name = server_executable_name()
    if (target / executable_name).is_file():
        return False
    with tempfile.TemporaryDirectory(prefix="helios-runtime-") as temp_name:
        staging = Path(temp_name)
        for index, (name, meta) in enumerate(archives):
            archive = downloads / name
            if not archive.is_file() or archive.stat().st_size != int(meta["size"]):
                print(f"  Downloading {name}", flush=True)
                _download_with_progress(str(meta["url"]), archive, int(meta["size"]))
            else:
                print(f"  Using cached {name}", flush=True)
            _safe_extract(archive, staging / f"part-{index}")
        combined = staging / "combined"
        combined.mkdir()
        for part in sorted(staging.glob("part-*")):
            for item in part.iterdir():
                destination_item = combined / item.name
                if item.is_dir():
                    shutil.copytree(item, destination_item, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, destination_item)
        _flatten_staging(combined, target)
    return True


def _verify_executable(executable: Path) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            cwd=str(executable.parent),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    output = (completed.stdout + "\n" + completed.stderr).strip()
    if completed.returncode != 0:
        return False, output[-600:] or f"exit code {completed.returncode}"
    return True, output.splitlines()[0] if output else "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download llama.cpp server binaries for LiMu Helios 2.1.")
    parser.add_argument("--variant", choices=["auto", "cpu", "cuda", "all"], default="auto")
    parser.add_argument("--version", default=None, help="llama.cpp release tag (default: config llama_version)")
    parser.add_argument("--force", action="store_true", help="Reinstall runtimes even when already present")
    parser.add_argument("--cpu-only-when-no-gpu", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    tag = args.version or config.server.llama_version
    try:
        hardware = detect_hardware()
    except Exception as exc:  # pragma: no cover - hardware detection should not crash install
        print(f"Warning: hardware detection failed ({exc}); assuming no GPU.", file=sys.stderr)
        hardware = None
    has_gpu = bool(hardware and hardware.gpus)

    if args.variant == "auto":
        want_cpu, want_cuda = True, has_gpu
    elif args.variant == "all":
        want_cpu, want_cuda = True, True
    elif args.variant == "cuda":
        want_cpu, want_cuda = False, True
    else:
        want_cpu, want_cuda = True, False

    if want_cuda and not has_gpu:
        print("No NVIDIA GPU detected. Skipping the CUDA runtime.")
        want_cuda = False
        want_cpu = want_cpu or args.variant == "auto"

    print(f"llama.cpp runtime {tag} for {platform.system()} {platform.machine()}")
    try:
        cpu_assets, cuda_assets = _platform_assets(tag)
        available = _fetch_release_assets(tag)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    plan: list[tuple[str, list[tuple[str, dict[str, object]]]]] = []
    if want_cpu:
        assets = [(name, available[name]) for name in cpu_assets if name in available]
        if not assets:
            print("Error: no CPU runtime asset found for this platform in the release.", file=sys.stderr)
            return 1
        plan.append(("cpu", assets))
    if want_cuda:
        assets = [(name, available[name]) for name in cuda_assets if name in available]
        if len(assets) != len(cuda_assets):
            print(
                "Warning: CUDA runtime assets were not found in this release. The CPU runtime will be used.",
                file=sys.stderr,
            )
        else:
            plan.append(("cuda", assets))

    downloads = config.runtime_dir / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    overall_ok = True
    for variant, assets in plan:
        target = config.runtime_dir / "llama" / variant
        executable = target / server_executable_name()
        if executable.is_file() and not args.force:
            ok, message = _verify_executable(executable)
            print(f"[{variant}] already installed: {executable} ({'ok' if ok else 'check failed: ' + message})")
            if not ok:
                print(f"  Use --force to reinstall the {variant} runtime.", file=sys.stderr)
                overall_ok = overall_ok and variant == "cuda"
            continue
        if args.force and target.exists():
            shutil.rmtree(target)
        print(f"[{variant}] installing into {target}")
        try:
            installed = _install_variant(target, assets, downloads)
        except (RuntimeError, DownloadError, OSError) as exc:
            print(f"[{variant}] installation failed: {exc}", file=sys.stderr)
            overall_ok = overall_ok and variant == "cuda"
            continue
        if not installed:
            print(f"[{variant}] already present")
        ok, message = _verify_executable(executable)
        if ok:
            print(f"[{variant}] installed and verified: {executable}")
        else:
            print(f"[{variant}] installed, but the startup check failed: {message}", file=sys.stderr)
            if variant == "cpu" or not want_cpu:
                overall_ok = False

    if overall_ok:
        print("Runtime setup complete. Next: python scripts/download_model.py")
        return 0
    print("Runtime setup did not finish cleanly. See the messages above.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
