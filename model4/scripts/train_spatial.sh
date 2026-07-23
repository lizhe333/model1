#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ID="${MODEL4_RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"

# The typed config also enforces these values; exporting them here makes the
# direct entrypoint unambiguous before control reaches the backend launcher.
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export NUM_PROCESSES="${NUM_PROCESSES:-4}"
export ACTION_VIDEO_FREQ_RATIO="${ACTION_VIDEO_FREQ_RATIO:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export GRAD_ACC="${GRAD_ACC:-16}"
export USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-true}"

cd "${PROJECT_ROOT}"
exec python3 -m model4.launch \
  --config "${PROJECT_ROOT}/model4/configs/libero_spatial.json" \
  --run-id "${RUN_ID}" \
  "$@"
