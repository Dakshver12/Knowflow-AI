@echo off
REM ---------------------------------------------------------------
REM  KnowFlow-AI single-server start (Windows). Double-click or run: start.bat
REM  Builds the React frontend once into frontend\dist and serves it
REM  directly from FastAPI — one window, one port, zero CORS setup.
REM  If port 8000 is blocked (WinError 10013), change PORT below.
REM ---------------------------------------------------------------
setlocal
set PORT=8000

cd /d "%~dp0"

if not exist backend\.env (
  copy backend\.env.example backend\.env >nul
  echo.
  echo [!] Created backend\.env from the example.
  echo     Open it, add your API key / provider settings, then run start.bat again.
  notepad backend\.env
  exit /b 1
)

if not exist backend\.venv (
  echo Creating Python virtual environment...
  python -m venv backend\.venv || (echo Python 3.11+ is required. & exit /b 1)
  call backend\.venv\Scripts\activate
  pip install -r backend\requirements.txt || exit /b 1
) else (
  call backend\.venv\Scripts\activate
)

if not exist frontend\dist\index.html (
  if not exist frontend\node_modules (
    echo Installing frontend dependencies...
    pushd frontend
    call npm install || exit /b 1
    popd
  )
  echo Building frontend bundle...
  pushd frontend
  set VITE_API_URL=
  call npm run build || exit /b 1
  popd
)

echo Starting KnowFlow-AI on http://localhost:%PORT% ...
start "" http://localhost:%PORT%
cd /d "%~dp0backend"
uvicorn app.main:app --port %PORT%
endlocal
