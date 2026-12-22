#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

HOST="${MEDJEPA_HOST:-127.0.0.1}"
PORT="${MEDJEPA_PORT:-8000}"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Shutting down MedJEPA dev stack..."
  if [[ -n "${FRONTEND_PID}" ]] && kill -0 "${FRONTEND_PID}" 2>/dev/null; then
    kill -TERM "${FRONTEND_PID}" 2>/dev/null || true
    wait "${FRONTEND_PID}" 2>/dev/null || true
  fi
  if [[ -n "${BACKEND_PID}" ]] && kill -0 "${BACKEND_PID}" 2>/dev/null; then
    kill -TERM "${BACKEND_PID}" 2>/dev/null || true
    wait "${BACKEND_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting MedJEPA backend on http://${HOST}:${PORT}..."
"${PYTHON_BIN}" -m uvicorn backend.app:app --host "${HOST}" --port "${PORT}" &
BACKEND_PID=$!

if [[ -d "${ROOT_DIR}/frontend" ]] && [[ -f "${ROOT_DIR}/frontend/package.json" ]]; then
  echo "Starting MedJEPA frontend on http://127.0.0.1:5173..."
  (
    cd "${ROOT_DIR}/frontend"
    npm run dev -- --host 127.0.0.1 --port 5173
  ) &
  FRONTEND_PID=$!
else
  echo "WARN: frontend/package.json not found; running backend only."
fi

wait
