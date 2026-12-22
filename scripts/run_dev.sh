#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Load key=value pairs from .env without overriding already-set environment variables
# and without executing arbitrary shell syntax.
load_dotenv_defaults() {
  local env_file="$1"
  [[ -f "${env_file}" ]] || return 0
  local line key val
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    if [[ "${line}" == export[[:space:]]* ]]; then
      line="${line#export}"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    [[ "${line}" != *=* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    val="${val#"${val%%[![:space:]]*}"}"
    if [[ "${val}" == \"* ]]; then
      val="${val#\"}"
      val="${val%%\"*}"
    elif [[ "${val}" == \'* ]]; then
      val="${val#\'}"
      val="${val%%\'*}"
    else
      val="${val%%#*}"
      val="${val%"${val##*[![:space:]]}"}"
    fi
    if [[ "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && [[ -z "${!key+x}" ]]; then
      export "${key}=${val}"
    fi
  done < "${env_file}"
}

load_dotenv_defaults "${ROOT_DIR}/.env"

HOST="${MEDJEPA_HOST:-127.0.0.1}"
PORT="${MEDJEPA_PORT:-8000}"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "ERROR: Neither ${ROOT_DIR}/.venv/bin/python nor python3 was found on PATH." >&2
  exit 1
fi

USE_SETSID=0
if command -v setsid >/dev/null 2>&1; then
  USE_SETSID=1
fi

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

stop_process_group() {
  local pid="$1"
  [[ -n "${pid}" ]] || return 0

  if (( USE_SETSID )); then
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
  else
    kill -TERM "${pid}" 2>/dev/null || true
  fi

  local tries=0
  while kill -0 "${pid}" 2>/dev/null && (( tries < 50 )); do
    sleep 0.1
    tries=$((tries + 1))
  done

  if kill -0 "${pid}" 2>/dev/null; then
    if (( USE_SETSID )); then
      kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
    else
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  fi
  wait "${pid}" 2>/dev/null || true
}

cleanup() {
  if (( CLEANED_UP )); then
    return
  fi
  CLEANED_UP=1
  echo ""
  echo "Shutting down MedJEPA dev stack..."
  stop_process_group "${FRONTEND_PID}"
  stop_process_group "${BACKEND_PID}"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Starting MedJEPA backend on http://${HOST}:${PORT}..."
if (( USE_SETSID )); then
  setsid "${PYTHON_BIN}" -m uvicorn backend.app:app --host "${HOST}" --port "${PORT}" &
else
  "${PYTHON_BIN}" -m uvicorn backend.app:app --host "${HOST}" --port "${PORT}" &
fi
BACKEND_PID=$!

PIDS=("${BACKEND_PID}")

if [[ -d "${ROOT_DIR}/frontend" ]] && [[ -f "${ROOT_DIR}/frontend/package.json" ]]; then
  echo "Starting MedJEPA frontend on http://127.0.0.1:5173..."
  if (( USE_SETSID )); then
    setsid bash -c 'cd "$1" && exec npm run dev -- --host 127.0.0.1 --port 5173' _ "${ROOT_DIR}/frontend" &
  else
    (
      cd "${ROOT_DIR}/frontend"
      exec npm run dev -- --host 127.0.0.1 --port 5173
    ) &
  fi
  FRONTEND_PID=$!
  PIDS+=("${FRONTEND_PID}")
else
  echo "WARN: frontend/package.json not found; running backend only."
fi

set +e
wait -n "${PIDS[@]}"
EXIT_CODE=$?
set -e

if (( EXIT_CODE != 0 )); then
  echo "ERROR: A MedJEPA dev process exited unexpectedly (code ${EXIT_CODE}); shutting down remaining services." >&2
fi
exit "${EXIT_CODE}"
