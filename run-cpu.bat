@echo off
setlocal
cd /d "%~dp0"

rem Prefer a project-local virtual environment, fall back to system Python.
if exist "venv\Scripts\python.exe" (
    set "PY=venv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

rem CPU only -> CPUExecutionProvider.
"%PY%" run.py --execution-provider cpu %*
