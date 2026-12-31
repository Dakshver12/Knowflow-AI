#!/usr/bin/env bash
# KnowFlow-AI single-server start (macOS / Linux): ./start.sh
# Builds frontend/dist once and serves both UI and API from FastAPI.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"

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

if [ ! -f frontend/dist/index.html ]; then
  if [ ! -d frontend/node_modules ]; then
    echo "Installing frontend dependencies..."
    (cd frontend && npm install)
  fi
  echo "Building frontend bundle..."
  (cd frontend && VITE_API_URL="" npm run build)
fi

echo "KnowFlow-AI: http://localhost:$PORT (API docs: http://localhost:$PORT/docs)"
cd backend
exec .venv/bin/uvicorn app.main:app --port "$PORT"
