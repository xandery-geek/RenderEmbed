#!/usr/bin/env bash
set -euo pipefail

BENCHMARK_CONFIG=${1:-}
TRAINING_DIR=${2:-}
if [[ -z "${BENCHMARK_CONFIG}" || -z "${TRAINING_DIR}" ]]; then
  echo "Usage: $0 <benchmark_config.yaml> <training_dir> [additional_args]"
  exit 1
fi
if [[ ! -f "${BENCHMARK_CONFIG}" ]]; then
  echo "Benchmark config ${BENCHMARK_CONFIG} does not exist."
  exit 1
fi
if [[ ! -d "${TRAINING_DIR}" ]]; then
  echo "Training dir ${TRAINING_DIR} does not exist."
  exit 1
fi
if [[ ! -f "${TRAINING_DIR}/training_config.yaml" ]]; then
  echo "Training config ${TRAINING_DIR}/training_config.yaml does not exist."
  exit 1
fi
shift 2

python -m scripts.eval.evaluate_vidore \
  "${BENCHMARK_CONFIG}" \
  "${TRAINING_DIR}" \
  "$@"
