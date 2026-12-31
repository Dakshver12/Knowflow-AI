@echo off
REM ---------------------------------------------------------------
REM  KnowFlow-AI one-click start (Windows). Double-click or run: start.bat
REM  First run installs dependencies (the backend install is large).
REM  If port 8000 is blocked (WinError 10013), change BACKEND_PORT below.
REM ---------------------------------------------------------------
setlocal
set BACKEND_PORT=8000
set FRONTEND_PORT=5173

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

if not exist frontend\node_modules (
  echo Installing frontend dependencies...
  pushd frontend
  call npm install || exit /b 1
  popd
)

echo Starting backend on port %BACKEND_PORT% and frontend on port %FRONTEND_PORT%...
start "KnowFlow backend" cmd /k "cd /d %~dp0backend && call .venv\Scripts\activate && uvicorn app.main:app --reload --port %BACKEND_PORT%"
start "KnowFlow frontend" cmd /k "cd /d %~dp0frontend && set VITE_API_URL=http://localhost:%BACKEND_PORT%&& set VITE_PROXY_TARGET=http://localhost:%BACKEND_PORT%&& npm run dev -- --port %FRONTEND_PORT%"

timeout /t 6 >nul
start http://localhost:%FRONTEND_PORT%
echo.
echo Two windows opened (backend, frontend). Close them to stop the app.
endlocal
