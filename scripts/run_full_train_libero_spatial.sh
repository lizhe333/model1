#!/usr/bin/env bash
set -euo pipefail
cd /home/lizhe/data/I-003_fast_video_dit_to_wam
conda run -n fastwam-debug env PYTHONNOUSERSITE=1 \
  PYTHONPATH=/home/lizhe/data/I-003_fast_video_dit_to_wam:/home/lizhe/data/I-003_fast_video_dit_to_wam/src:/data/users/lizhe/FastWAM/src \
  DIFFSYNTH_MODEL_BASE_PATH=/data/public/models/FastWAM/checkpoints \
  DIFFSYNTH_SKIP_DOWNLOAD=true \
  python -m model1.train \
    --config model1/configs/full_train_libero_spatial.json \
    --output runs/I-003/model1/full_train_libero_spatial
