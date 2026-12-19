@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ====================================================
echo  LiMu Helios 2.1 - Installation
echo ====================================================
echo.
set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" (
  "%VPY%" -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
  if errorlevel 1 (
    echo ERROR: The existing .venv is not Python 3.11-3.13.
    echo Delete the .venv folder and run install.bat again.
    exit /b 1
  )
  echo [1/6] Using the existing virtual environment ...
  goto :install_deps
)

echo [1/6] Detecting Python 3.11-3.13 ...
set "PYTHON_CMD="
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=py -3"
)
if not defined PYTHON_CMD (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
  )
)
if not defined PYTHON_CMD (
  for %%V in (313 312 311) do (
    if not defined PYTHON_CMD (
      if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
    )
  )
)
if not defined PYTHON_CMD (
  echo ERROR: No compatible Python was found. Install Python 3.11, 3.12 or 3.13 from
  echo https://www.python.org/downloads/ and enable "Add python.exe to PATH".
  exit /b 1
)
%PYTHON_CMD% --version
if errorlevel 1 (
  echo ERROR: Python could not be started.
  exit /b 1
)

echo.
echo [2/6] Creating the virtual environment ...
if not exist ".venv\Scripts\python.exe" (
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 (
    echo ERROR: Could not create the virtual environment. Is the venv module installed?
    exit /b 1
  )
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
if errorlevel 1 (
  echo ERROR: The created virtual environment is not Python 3.11-3.13.
  exit /b 1
)

:install_deps
echo.
echo [3/6] Installing Python dependencies ...
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 (
  echo ERROR: Could not upgrade pip. Check your internet connection.
  exit /b 1
)
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: Dependency installation failed. Read the pip messages above.
  exit /b 1
)

echo.
echo [4/6] Installing the llama.cpp runtime (CPU, plus CUDA when an NVIDIA GPU is found) ...
"%VPY%" scripts\setup_runtime.py
if errorlevel 1 (
  echo ERROR: llama.cpp runtime setup failed. Read the messages above.
  exit /b 1
)

echo.
echo [5/6] Preparing project directories and verifying the installation ...
if not exist "data" mkdir "data"
if not exist "models" mkdir "models"
if not exist "runtime" mkdir "runtime"
"%VPY%" scripts\verify_installation.py --check-embeddings --skip-model
if errorlevel 1 (
  echo ERROR: Installation verification failed. Read the messages above.
  exit /b 1
)

echo.
echo [6/6] Model installation
echo The language model is downloaded separately from its official source and verified.
echo Run this command to download the default model (about 1.1 GB):
echo.
echo     "%VPY%" scripts\download_model.py
echo.
echo For a smaller fallback model (about 0.5 GB):
echo     "%VPY%" scripts\download_model.py --model-id qwen2.5-0.5b-instruct-q4_k_m
echo.
echo ====================================================
echo Installation complete.
echo Start Helios with: run.bat
echo ====================================================
exit /b 0
