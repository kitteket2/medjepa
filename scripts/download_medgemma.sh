#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${MEDGEMMA_OUT_DIR:-${ROOT_DIR}/models/medgemma}"
VARIANT="${MEDGEMMA_VARIANT:-2}"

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

download_and_verify() {
  local filename="$1"
  local url="https://huggingface.co/${HF_REPO}/resolve/main/${filename}"
  local dest="${OUT_DIR}/${filename}"

  echo "Downloading ${filename} from ${HF_REPO} -> ${dest}"
  curl -C - -fL --retry 3 --retry-delay 5 -o "${dest}" "${url}"

  if [[ ! -f "${dest}" ]]; then
    echo "ERROR: Downloaded file not found: ${dest}" >&2
    exit 1
  fi

  local size_bytes
  size_bytes="$(stat -c %s "${dest}")"
  local min_bytes=$((100 * 1024 * 1024))
  if (( size_bytes <= min_bytes )); then
    echo "ERROR: ${dest} is too small (${size_bytes} bytes <= ${min_bytes} bytes)." >&2
    exit 1
  fi

  local magic
  magic="$(head -c 4 "${dest}" | tr -dc 'A-Za-z0-9')"
  if [[ "${magic}" != "GGUF" ]]; then
    echo "ERROR: ${dest} does not have valid GGUF magic header (got '${magic}')." >&2
    exit 1
  fi

  local size_mb=$((size_bytes / 1024 / 1024))
  echo "Verified ${dest}: ${size_mb} MiB (${size_bytes} bytes), magic=GGUF"
}

download_and_verify "${MODEL_FILE}"
download_and_verify "${MMPROJ_FILE}"

echo "MedGemma weights ready in ${OUT_DIR}."
