@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run install.bat first.
  exit /b 1
)
set "VPY=.venv\Scripts\python.exe"

echo ====================================================
echo  LiMu Helios 2.1 - Update
echo ====================================================
"%VPY%" -m pip install --upgrade -r requirements.txt
if errorlevel 1 (
  echo ERROR: Dependency update failed.
  exit /b 1
)
"%VPY%" scripts\setup_runtime.py
if errorlevel 1 (
  echo ERROR: Runtime update failed.
  exit /b 1
)
"%VPY%" scripts\verify_installation.py
if errorlevel 1 (
  echo ERROR: Verification failed after the update.
  exit /b 1
)
echo.
echo Update complete. Your models, knowledge database and conversations were not changed.
exit /b 0
