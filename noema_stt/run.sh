#!/usr/bin/env bash
set -euo pipefail

OPTIONS_FILE="/data/options.json"
export HF_HOME="/opt/noema_stt/hf_cache"

MODEL="gigaam-v4-e2e-ctc"
QUANTIZATION="int8"
DEBUG="false"

if [[ -f "${OPTIONS_FILE}" ]]; then
  MODEL="$(jq -r '.model // "gigaam-v4-e2e-ctc"' "${OPTIONS_FILE}")"
  QUANTIZATION="$(jq -r '.quantization // "int8"' "${OPTIONS_FILE}")"
  DEBUG="$(jq -r '.debug // false' "${OPTIONS_FILE}")"
fi

if [[ "${QUANTIZATION}" == "int8" && ( "${MODEL}" == "gigaam-v4-e2e-ctc" || "${MODEL}" == "gigaam-v4-e2e-rnnt" ) ]]; then
  export HF_HUB_OFFLINE="1"
else
  export HF_HOME="/data/hf_cache"
  mkdir -p "${HF_HOME}"
fi

ARGS=(
  --model "${MODEL}"
  --quantization "${QUANTIZATION}"
  --uri "tcp://0.0.0.0:10300"
)
if [[ "${DEBUG}" == "true" ]]; then
  ARGS+=(--debug)
fi

exec python3 /opt/noema_stt/wyoming_noema_stt.py "${ARGS[@]}"
