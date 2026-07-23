#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${PROJECT_ROOT}/Light-WAM/checkpoints}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${PROJECT_ROOT}/runs/I-003/model4/cache/hf_datasets}"
export PIP_CONFIG_FILE="${PIP_CONFIG_FILE:-/dev/null}"
export FASTWAM_STRICT_DATASET_ERRORS="${FASTWAM_STRICT_DATASET_ERRORS:-true}"

export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export NUM_PROCESSES="${NUM_PROCESSES:-4}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29584}"
export RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)_model4_full_b2_smoke}"
export RUN_TAG="${RUN_TAG:-model4_full_b2_4gpu_smoke}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/runs/I-003/model4/smoke/backend_runs/${RUN_ID}}"

export BATCH_SIZE="${BATCH_SIZE:-1}"
export GRAD_ACC="${GRAD_ACC:-1}"
export NUM_WORKERS="${NUM_WORKERS:-0}"
export EVAL_EVERY=0
export MAX_STEPS=1
export SAVE_EVERY=0
export WARMUP_STEPS=0
export NUM_EPOCHS=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-false}"
export LONG_VIDEO_GRADIENT_CHECKPOINTING="${LONG_VIDEO_GRADIENT_CHECKPOINTING:-${USE_GRADIENT_CHECKPOINTING}}"
export SHORT_DYNAMICS_GRADIENT_CHECKPOINTING="${SHORT_DYNAMICS_GRADIENT_CHECKPOINTING:-true}"
export OBSERVATION_GRADIENT_CHECKPOINTING="${OBSERVATION_GRADIENT_CHECKPOINTING:-${USE_GRADIENT_CHECKPOINTING}}"
export ACTION_DIT_GRADIENT_CHECKPOINTING="${ACTION_DIT_GRADIENT_CHECKPOINTING:-${USE_GRADIENT_CHECKPOINTING}}"

BENCHMARK_WARMUP_STEPS="${BENCHMARK_WARMUP_STEPS:-0}"
BENCHMARK_MEASURE_STEPS="${BENCHMARK_MEASURE_STEPS:-1}"
BENCHMARK_OUTPUT_FILENAME="${BENCHMARK_OUTPUT_FILENAME:-model4_smoke_benchmark.json}"
BENCHMARK_DESCRIPTION="${BENCHMARK_DESCRIPTION:-model4_full_b2_four_gpu_optimizer_step_smoke}"

exec conda run --no-capture-output -n lightwam-libero-eval \
  bash "${PROJECT_ROOT}/model4/scripts/train_backend.sh" \
  "model=model4_full_b2" \
  "benchmark.enabled=true" \
  "benchmark.warmup_steps=${BENCHMARK_WARMUP_STEPS}" \
  "benchmark.measure_steps=${BENCHMARK_MEASURE_STEPS}" \
  "benchmark.output_filename=${BENCHMARK_OUTPUT_FILENAME}" \
  "benchmark.description=${BENCHMARK_DESCRIPTION}" \
  "log_every=1" \
  "train_visualization.enabled=false"
