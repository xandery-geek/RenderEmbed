#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CONFIG_FILE=$1
if [[ -z "${CONFIG_FILE}" ]]; then
  echo "Usage: $0 <config_file> [additional_args]"
  exit 1
fi
shift

if [[ "${CONFIG_FILE}" == *qwen25* ]]; then
  TRAIN_MODULE="scripts.configs.qwen2_5.train_renderqwen25_model"
else
  echo "Error: Unknown config file pattern. Please use a valid config file."
  exit 1
fi

accelerate launch --multi_gpu -m "${TRAIN_MODULE}" \
  --config-file "${CONFIG_FILE}" \
  "$@"
