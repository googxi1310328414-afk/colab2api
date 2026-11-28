@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "PORT=7860"
if not "%~1"=="" set "PORT=%~1"
set "HOST=127.0.0.1"
if not "%COLAB2API_HOST%"=="" set "HOST=%COLAB2API_HOST%"
if not "%COLAB2API_PORT%"=="" if "%~1"=="" set "PORT=%COLAB2API_PORT%"

echo ====================================================================
echo   Colab2API Gateway Launcher (Windows)
echo ====================================================================

rem 1. Auto-probe Python executable (.venv -> venv -> miniconda -> anaconda -> PATH)
set "PY_EXE="
for %%P in (
    "%~dp0.venv\Scripts\python.exe"
    "%~dp0venv\Scripts\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "%LOCALAPPDATA%\miniconda3\python.exe"
    "C:\ProgramData\miniconda3\python.exe"
    "%USERPROFILE%\anaconda3\python.exe"
) do (
    if not defined PY_EXE if exist %%~P (
        set "PY_EXE=%%~P"
    )
)
if not defined PY_EXE (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        if not defined PY_EXE set "PY_EXE=%%I"
    )
)
if not defined PY_EXE (
    echo [ERROR] Python 3.11+ was not found in .venv, Miniconda, or PATH.
    echo         Please install Python or activate your environment first.
    pause
    exit /b 1
)

echo [INFO] Python : "%PY_EXE%"

rem 2. Verify core dependencies
"%PY_EXE%" -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Core packages ^(fastapi / uvicorn^) are missing in "%PY_EXE%".
    echo         Run: "%PY_EXE%" -m pip install -r requirements.txt
    pause
    exit /b 1
)

rem 3. Pre-flight check if target port is already listening
"%PY_EXE%" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); busy=(s.connect_ex(('127.0.0.1', int(sys.argv[1])))==0); s.close(); sys.exit(1 if busy else 0)" %PORT%
if errorlevel 1 (
    echo [WARN] Port %PORT% is already in use on 127.0.0.1.
    echo        Opening existing console at http://127.0.0.1:%PORT% ...
    start "" "http://127.0.0.1:%PORT%"
    exit /b 0
)

echo [INFO] Starting Colab2API on http://%HOST%:%PORT% ...
echo [INFO] Waiting for /health HTTP 200 before opening browser...

rem 4. Async readiness waiter: opens browser ONLY after GET /health returns HTTP 200
start "" /b "%PY_EXE%" -c "import sys,time,urllib.request,webbrowser; u,p=sys.argv[1],sys.argv[2]; exec('for _ in range(110):\n try:\n  with urllib.request.urlopen(u,timeout=1.5) as r:\n   if r.status==200: webbrowser.open(p); break\n except Exception:\n  time.sleep(0.4)')" "http://127.0.0.1:%PORT%/health" "http://127.0.0.1:%PORT%"

rem 5. Launch gateway server in foreground
"%PY_EXE%" main.py --host %HOST% --port %PORT%
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] Colab2API exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
