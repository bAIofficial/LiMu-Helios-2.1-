"""Build the Windows installer EXE for LiMu Helios 2.1.

The installer is a small .NET console program compiled with the C# compiler
that is included in Windows. It embeds a zip of the project files (no models,
runtime, data or .venv). When run, it extracts the project, runs install.bat,
downloads and verifies the model, prepares the embedding model and creates
Desktop and Start Menu shortcuts.

Usage:
    .venv\\Scripts\\python.exe installer\\build_installer.py
    .venv\\Scripts\\python.exe installer\\build_installer.py --output dist\\Setup.exe
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALLER_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "dist" / "LiMu-Helios-2.1-Setup.exe"
EXCLUDED_PREFIXES = ("installer/", "dist/", ".git/")


def find_csc() -> Path:
    """Find the C# compiler that ships with the .NET Framework on Windows."""
    found = shutil.which("csc")
    if found:
        return Path(found)
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    candidates = [
        windir / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe",
        windir / "Microsoft.NET" / "Framework" / "v4.0.30319" / "csc.exe",
        windir / "Microsoft.NET" / "Framework64" / "v3.5" / "csc.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit("ERROR: csc.exe was not found. It is part of the .NET Framework on Windows.")


def collect_files() -> list[Path]:
    """List the project files to embed, using git to respect .gitignore."""
    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"ERROR: git is needed to list the project files: {exc}") from exc
    names = [name for name in completed.stdout.decode("utf-8").split("\0") if name]
    files: list[Path] = []
    for name in sorted(set(names)):
        if name.startswith(EXCLUDED_PREFIXES):
            continue
        path = ROOT / name
        if path.is_file():
            files.append(path)
    return files


def build(output: Path = DEFAULT_OUTPUT, *, quiet: bool = False) -> Path:
    csc = find_csc()
    files = collect_files()
    if not any(path.name == "install.bat" for path in files):
        raise SystemExit("ERROR: install.bat is missing from the project files.")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="helios-installer-") as temp_name:
        payload = Path(temp_name) / "payload.zip"
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        command = [
            str(csc),
            "/nologo",
            "/target:exe",
            "/optimize+",
            "/platform:anycpu",
            f"/out:{output}",
            f"/resource:{payload},payload.zip",
            "/r:System.IO.Compression.dll",
            "/r:System.IO.Compression.FileSystem.dll",
            "/r:Microsoft.CSharp.dll",
            str(INSTALLER_DIR / "Installer.cs"),
        ]
        completed = subprocess.run(command, cwd=str(INSTALLER_DIR), capture_output=True, text=True)
        if completed.returncode != 0:
            sys.stderr.write(completed.stdout)
            sys.stderr.write(completed.stderr)
            raise SystemExit("ERROR: the installer could not be compiled.")
        if completed.stdout.strip() and not quiet:
            print(completed.stdout.strip())
    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"Installer built: {output} ({size_mb:.2f} MB, {len(files)} project files)")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the LiMu Helios 2.1 Windows installer EXE.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Path of the installer EXE to build.")
    parser.add_argument("--quiet", action="store_true", help="Do not print compiler output.")
    args = parser.parse_args(argv)
    build(Path(args.output), quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
