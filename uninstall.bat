@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo This removes the Python virtual environment (.venv) only.
echo Models, the knowledge database, conversations, configuration and runtime files are KEPT.
echo To remove those too, delete the models, data and runtime folders yourself.
echo.
choice /C YN /M "Remove the .venv folder now"
if errorlevel 2 (
  echo Cancelled. Nothing was removed.
  exit /b 0
)
if errorlevel 1 (
  if exist ".venv" (
    rmdir /s /q ".venv"
    if exist ".venv" (
      echo ERROR: Could not remove .venv. Close any program using it and try again.
      exit /b 1
    )
  )
  echo Removed .venv. Your data, models and configuration are still in this folder.
)
exit /b 0
