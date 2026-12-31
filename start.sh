#!/usr/bin/env bash
# KnowFlow-AI one-command start (macOS / Linux): ./start.sh
# First run installs dependencies. Ctrl+C stops both servers.
set -euo pipefail
cd "$(dirname "$0")"

BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

if [ ! -f backend/.env ]; then
  cp backend/.env.example backend/.env
  echo "[!] Created backend/.env from the example. Add your API key / provider settings, then run ./start.sh again."
  exit 1
fi

if [ ! -d backend/.venv ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv backend/.venv
  backend/.venv/bin/pip install -r backend/requirements.txt
fi

if [ ! -d frontend/node_modules ]; then
  echo "Installing frontend dependencies..."
  (cd frontend && npm install)
fi

cleanup() { kill "${BACK_PID:-}" "${FRONT_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

(cd backend && .venv/bin/uvicorn app.main:app --reload --port "$BACKEND_PORT") &
BACK_PID=$!
(cd frontend && VITE_API_URL="http://localhost:$BACKEND_PORT" VITE_PROXY_TARGET="http://localhost:$BACKEND_PORT" npm run dev -- --port "$FRONTEND_PORT") &
FRONT_PID=$!

echo "Backend:  http://localhost:$BACKEND_PORT/docs"
echo "Frontend: http://localhost:$FRONTEND_PORT"
wait
