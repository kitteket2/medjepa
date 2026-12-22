#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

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

OUT_DIR="${MEDGEMMA_OUT_DIR:-${ROOT_DIR}/models/medgemma}"
VARIANT="${MEDGEMMA_VARIANT:-2}"
MIN_BYTES=$((100 * 1024 * 1024))

mkdir -p "${OUT_DIR}"

if [[ "${VARIANT}" == "1.5" ]]; then
  HF_REPO="${MEDGEMMA_HF_REPO:-unsloth/medgemma-1.5-4b-it-GGUF}"
  MODEL_FILE="${MEDGEMMA_MODEL_FILE:-medgemma-1.5-4b-it-Q4_K_M.gguf}"
  MMPROJ_FILE="${MEDGEMMA_MMPROJ_FILE:-mmproj-F16.gguf}"
elif [[ "${VARIANT}" == "2" || "${VARIANT}" == "auto" ]]; then
  HF_REPO="${MEDGEMMA_HF_REPO:-ggml-org/medgemma-2-E4B-it-GGUF}"
  MODEL_FILE="${MEDGEMMA_MODEL_FILE:-medgemma-2-E4B-it-Q4_K_M.gguf}"
  MMPROJ_FILE="${MEDGEMMA_MMPROJ_FILE:-mmproj-medgemma-2-E4B-it-Q8_0.gguf}"
else
  echo "ERROR: Unsupported MEDGEMMA_VARIANT='${VARIANT}'. Use '2', '1.5', or 'auto'." >&2
  exit 1
fi

verify_gguf_file() {
  local filepath="$1"
  [[ -f "${filepath}" ]] || return 1

  local size_bytes
  size_bytes="$(stat -c %s "${filepath}")"
  if (( size_bytes <= MIN_BYTES )); then
    return 1
  fi

  local magic
  magic="$(head -c 4 "${filepath}" | tr -dc 'A-Za-z0-9')"
  [[ "${magic}" == "GGUF" ]] || return 1
  return 0
}

download_and_verify() {
  local filename="$1"
  local url="https://huggingface.co/${HF_REPO}/resolve/main/${filename}"
  local dest="${OUT_DIR}/${filename}"
  local part="${dest}.part"

  if verify_gguf_file "${dest}"; then
    local existing_bytes existing_mb
    existing_bytes="$(stat -c %s "${dest}")"
    existing_mb=$((existing_bytes / 1024 / 1024))
    echo "Already present and verified: ${dest} (${existing_mb} MiB, magic=GGUF); skipping download."
    return 0
  fi

  local -a auth_args=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi

  echo "Downloading ${filename} from ${HF_REPO} -> ${part}"
  local curl_rc=0
  if [[ -f "${part}" ]]; then
    curl -C - -fL --retry 3 --retry-delay 5 "${auth_args[@]}" -o "${part}" "${url}" || curl_rc=$?
    if (( curl_rc == 22 || curl_rc == 33 )); then
      echo "WARN: Resumed download returned HTTP/range error (rc=${curl_rc}); restarting clean download..." >&2
      rm -f "${part}"
      curl_rc=0
      curl -fL --retry 3 --retry-delay 5 "${auth_args[@]}" -o "${part}" "${url}" || curl_rc=$?
    fi
  else
    curl -fL --retry 3 --retry-delay 5 "${auth_args[@]}" -o "${part}" "${url}" || curl_rc=$?
  fi

  if (( curl_rc != 0 )); then
    echo "ERROR: Failed to download ${url} (curl exit ${curl_rc})." >&2
    exit "${curl_rc}"
  fi

  if ! verify_gguf_file "${part}"; then
    local bad_size=0
    if [[ -f "${part}" ]]; then
      bad_size="$(stat -c %s "${part}")"
    fi
    echo "ERROR: Downloaded file failed size/GGUF verification (${part}, ${bad_size} bytes); removing corrupt artifact." >&2
    rm -f "${part}"
    exit 1
  fi

  mv -f "${part}" "${dest}"
  local size_bytes size_mb
  size_bytes="$(stat -c %s "${dest}")"
  size_mb=$((size_bytes / 1024 / 1024))
  echo "Verified ${dest}: ${size_mb} MiB (${size_bytes} bytes), magic=GGUF"
}

download_and_verify "${MODEL_FILE}"
download_and_verify "${MMPROJ_FILE}"

echo "MedGemma weights ready in ${OUT_DIR}."
