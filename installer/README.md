# LiMu Helios 2.1 Windows installer

`build_installer.py` builds `dist/LiMu-Helios-2.1-Setup.exe`. The EXE is a small .NET console program compiled with the C# compiler that ships with Windows. It contains the project files (no models, no runtime, no `.venv`, no local data).

## Build

```bat
.venv\Scripts\python.exe installer\build_installer.py
```

The build needs Python and `git` (to list the project files and respect `.gitignore`). It needs no extra Python packages and no Inno Setup or WiX.

## What the installer does

1. Extracts the application files to `%LOCALAPPDATA%\LiMu-Helios-2.1` (or the folder given with `--dir`). An existing installation is updated in place; models, runtime, databases and conversations are kept.
2. Runs `install.bat`: creates `.venv`, installs the Python dependencies, installs the llama.cpp runtime (CPU, plus CUDA when an NVIDIA GPU is found) and verifies the environment.
3. Downloads the default Qwen2.5-1.5B-Instruct Q4_K_M model (about 1.1 GB) from its official source and checks its size and SHA-256. Internet access is needed for this step.
4. Runs `verify_installation.py --check-embeddings --skip-model`, which checks Python, dependencies, runtime and databases and also prepares the local embedding model. (The model file itself was already checked by the downloader in step 3. The memory plan is checked again whenever Helios loads the model.)
5. Creates a "LiMu Helios 2.1" shortcut on the Desktop and in the Start Menu. Each shortcut starts `run.bat`, which opens the main menu.

## Usage

Double-click `LiMu-Helios-2.1-Setup.exe`, or run it from a terminal:

```bat
LiMu-Helios-2.1-Setup.exe --dir D:\LiMu-Helios-2.1
LiMu-Helios-2.1-Setup.exe --skip-model --no-shortcuts --no-pause
LiMu-Helios-2.1-Setup.exe --help
```

| Option | Meaning |
|---|---|
| `--dir <folder>` | Install into this folder. Default: `%LOCALAPPDATA%\LiMu-Helios-2.1` |
| `--skip-model` | Do not download the language model. Run `scripts\download_model.py` later. |
| `--no-shortcuts` | Do not create shortcuts. |
| `--no-pause` | Do not wait for Enter before closing. |

To remove an installation later, run `uninstall.bat` in the install folder.
