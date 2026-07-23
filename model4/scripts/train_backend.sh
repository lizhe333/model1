#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BACKEND_ROOT="${PROJECT_ROOT}/model4/third_party/light_wam"
HYDRA_CONFIG_ROOT="${PROJECT_ROOT}/model4/configs/hydra"
cd "${BACKEND_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

TASK_NAME="${TASK_NAME:-libero_uncond_2cam224_1e-4}"
SUITE_NAME="${SUITE_NAME:-libero}"
EXTRA_ARGS=("$@")

GPU_IDS="${GPU_IDS:-0,1,2,3}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29577}"
RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)_$$}"
RUN_TAG="${RUN_TAG:-${SUITE_NAME}_model4_full_b2}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/runs/I-003/model4/backend_runs/${RUN_ID}}"
WANDB_PROJECT="${WANDB_PROJECT:-light-wam}"
WANDB_NAME="${WANDB_NAME:-${RUN_TAG}_${RUN_ID}}"
WANDB_MODE="${WANDB_MODE:-offline}"
RESUME="${RESUME:-null}"

DATASET_DIR="${DATASET_DIR:-${PROJECT_ROOT}/Light-WAM/data/libero_mujoco3.3.2/libero_spatial_no_noops_lerobot}"
DATASET_DIRS="${DATASET_DIRS:-}"
LATENT_CACHE_DIR="${LATENT_CACHE_DIR:-${PROJECT_ROOT}/Light-WAM/data/latent_cache_Wan2.1-T2V-1.3B/libero_spatial_2cam224_ratio1}"
TEXT_EMBED_CACHE_DIR="${TEXT_EMBED_CACHE_DIR:-${PROJECT_ROOT}/Light-WAM/data/text_embeds_cache/libero_wan21t2b}"
PRETRAINED_NORM_STATS_PATH="${PRETRAINED_NORM_STATS_PATH:-${PROJECT_ROOT}/runs/I-003/model3/backend_runs/2026-07-22_model3_clean_lightwam_b16_ga1/dataset_stats.json}"
PRETRAINED_NORM_STATS_SHA256="${PRETRAINED_NORM_STATS_SHA256:-1f7f5e21fb94ea13f6b77ae9145ac51d9b8bf7801e9a3820835afd3055f082fe}"
export FASTWAM_STRICT_DATASET_ERRORS="${FASTWAM_STRICT_DATASET_ERRORS:-true}"

NUM_FRAMES="${NUM_FRAMES:-33}"
ACTION_VIDEO_FREQ_RATIO="${ACTION_VIDEO_FREQ_RATIO:-1}"
VIDEO_SIZE="${VIDEO_SIZE:-[224,448]}"
CONCAT_MULTI_CAMERA="${CONCAT_MULTI_CAMERA:-horizontal}"
NUM_OUTPUT_CAMERAS="${NUM_OUTPUT_CAMERAS:-2}"
OUTCOME_HORIZON="${OUTCOME_HORIZON:-8}"

BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EVAL_EVERY="${EVAL_EVERY:-0}"
MAX_STEPS="${MAX_STEPS:-60000}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
NUM_EPOCHS="${NUM_EPOCHS:-25}"
LOG_EVERY="${LOG_EVERY:-1}"

MODEL3_WARMSTART_PATH="${MODEL3_WARMSTART_PATH:-${PROJECT_ROOT}/runs/I-003/model3/backend_runs/2026-07-22_model3_clean_lightwam_b16_ga1/checkpoints/weights/step_035000.pt}"
MODEL3_WARMSTART_SHA256="${MODEL3_WARMSTART_SHA256:-2ebf7f46d9fb1ebf4276f0cdf8936367ed0d15a68389141d5f1f7e054f05a237}"

LONG_LATENT_FRAMES="${LONG_LATENT_FRAMES:-9}"
SHORT_LATENT_FRAMES="${SHORT_LATENT_FRAMES:-3}"
SHORT_VIDEO_FRAMES="${SHORT_VIDEO_FRAMES:-9}"
LONG_ACTION_HORIZON="${LONG_ACTION_HORIZON:-32}"
ACTIONS_PER_LATENT_TRANSITION="${ACTIONS_PER_LATENT_TRANSITION:-4}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-4}"
CANDIDATE_MICROBATCH="${CANDIDATE_MICROBATCH:-1}"
ACTION_INFERENCE_STEPS="${ACTION_INFERENCE_STEPS:-10}"
VIDEO_INFERENCE_STEPS="${VIDEO_INFERENCE_STEPS:-10}"
NEGATIVE_ACTION_OFFSET="${NEGATIVE_ACTION_OFFSET:-0.25}"

LAMBDA_LONG_VIDEO="${LAMBDA_LONG_VIDEO:-1.0}"
LAMBDA_DYNAMICS="${LAMBDA_DYNAMICS:-1.0}"
LAMBDA_ACTION="${LAMBDA_ACTION:-1.0}"
LAMBDA_PROGRESS="${LAMBDA_PROGRESS:-0.25}"
LAMBDA_TERMINAL="${LAMBDA_TERMINAL:-0.1}"
LAMBDA_RANK="${LAMBDA_RANK:-0.1}"
RANK_MARGIN="${RANK_MARGIN:-0.2}"
TERMINAL_POSITIVE_WEIGHT="${TERMINAL_POSITIVE_WEIGHT:-8.0}"

USE_WAM_ADAPTER="${USE_WAM_ADAPTER:-true}"
FREEZE_BACKBONE="${FREEZE_BACKBONE:-true}"
REMOVE_ORIGINAL_ACTION_EXPERT="${REMOVE_ORIGINAL_ACTION_EXPERT:-true}"
ADAPTER_LAYERS="${ADAPTER_LAYERS:-[8,16,24]}"
ADAPTER_DIM="${ADAPTER_DIM:-256}"
ADAPTER_SCALE="${ADAPTER_SCALE:-1.0}"

USE_BACKBONE_LORA="${USE_BACKBONE_LORA:-true}"
LORA_LAYER_INDICES="${LORA_LAYER_INDICES:-[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29]}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-['self_attn.q','self_attn.k','self_attn.v','self_attn.o','cross_attn.q','cross_attn.k','cross_attn.v','cross_attn.o','ffn.0','ffn.2']}"
LORA_RANK="${LORA_RANK:-64}"
LORA_ALPHA="${LORA_ALPHA:-128.0}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"

TEMPORAL_WEIGHTING_ENABLED="${TEMPORAL_WEIGHTING_ENABLED:-true}"
TEMPORAL_PREFIX_STEPS="${TEMPORAL_PREFIX_STEPS:-8}"
TEMPORAL_PREFIX_WEIGHT="${TEMPORAL_PREFIX_WEIGHT:-1.0}"
TEMPORAL_TAIL_WEIGHT="${TEMPORAL_TAIL_WEIGHT:-0.0}"

LEARNING_RATE="${LEARNING_RATE:-1e-4}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-cosine}"
PARAMETER_REPORT_ENABLED="${PARAMETER_REPORT_ENABLED:-true}"
USE_GRADIENT_CHECKPOINTING="${USE_GRADIENT_CHECKPOINTING:-false}"
LONG_VIDEO_GRADIENT_CHECKPOINTING="${LONG_VIDEO_GRADIENT_CHECKPOINTING:-${USE_GRADIENT_CHECKPOINTING}}"
SHORT_DYNAMICS_GRADIENT_CHECKPOINTING="${SHORT_DYNAMICS_GRADIENT_CHECKPOINTING:-true}"
OBSERVATION_GRADIENT_CHECKPOINTING="${OBSERVATION_GRADIENT_CHECKPOINTING:-${USE_GRADIENT_CHECKPOINTING}}"
ACTION_DIT_GRADIENT_CHECKPOINTING="${ACTION_DIT_GRADIENT_CHECKPOINTING:-${USE_GRADIENT_CHECKPOINTING}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATASET_OVERRIDE_ARGS=()
if [[ -n "${DATASET_DIRS}" ]]; then
  DATASET_OVERRIDE_ARGS+=("data.train.dataset_dirs=${DATASET_DIRS}")
elif [[ -n "${DATASET_DIR}" ]]; then
  DATASET_OVERRIDE_ARGS+=("data.train.dataset_dirs=['${DATASET_DIR}']")
fi
if [[ -n "${LATENT_CACHE_DIR}" ]]; then
  DATASET_OVERRIDE_ARGS+=("data.train.latent_cache_dir=${LATENT_CACHE_DIR}")
fi
if [[ -n "${TEXT_EMBED_CACHE_DIR}" ]]; then
  DATASET_OVERRIDE_ARGS+=("data.train.text_embedding_cache_dir='${TEXT_EMBED_CACHE_DIR}'")
fi

if [[ "${ACTION_VIDEO_FREQ_RATIO}" != "1" ]]; then
  echo "[error] Model4 full B2 requires ACTION_VIDEO_FREQ_RATIO=1" >&2
  exit 2
fi
if [[ "${LONG_LATENT_FRAMES}" != "9" || "${SHORT_LATENT_FRAMES}" != "3" ]]; then
  echo "[error] Model4 full B2 requires long/short latent frames 9/3" >&2
  exit 2
fi
if [[ "${EVAL_EVERY}" != "0" ]]; then
  echo "[error] Model4 disables the legacy 33-frame Trainer evaluator; use the model4 LIBERO infer_action evaluator" >&2
  exit 2
fi
if [[ ! -f "${MODEL3_WARMSTART_PATH}" ]]; then
  echo "[error] pinned model3 warm-start checkpoint is missing: ${MODEL3_WARMSTART_PATH}" >&2
  exit 2
fi
ACTUAL_WARMSTART_SHA256="$(sha256sum "${MODEL3_WARMSTART_PATH}" | cut -d' ' -f1)"
if [[ "${ACTUAL_WARMSTART_SHA256}" != "${MODEL3_WARMSTART_SHA256}" ]]; then
  echo "[error] model3 warm-start sha256 mismatch" >&2
  exit 2
fi
if [[ ! -f "${LATENT_CACHE_DIR}/meta.json" ]]; then
  echo "[error] ratio-1 latent cache is not ready: ${LATENT_CACHE_DIR}/meta.json" >&2
  exit 2
fi
if [[ ! -f "${LATENT_CACHE_DIR}/index.pt" ]]; then
  echo "[error] ratio-1 latent cache index is not ready: ${LATENT_CACHE_DIR}/index.pt" >&2
  exit 2
fi
if [[ ! -f "${PRETRAINED_NORM_STATS_PATH}" ]]; then
  echo "[error] pinned Model3 normalization stats are missing: ${PRETRAINED_NORM_STATS_PATH}" >&2
  exit 2
fi
ACTUAL_NORM_STATS_SHA256="$(sha256sum "${PRETRAINED_NORM_STATS_PATH}" | cut -d' ' -f1)"
if [[ "${ACTUAL_NORM_STATS_SHA256}" != "${PRETRAINED_NORM_STATS_SHA256}" ]]; then
  echo "[error] Model3 normalization-stats sha256 mismatch" >&2
  exit 2
fi

echo "[launch] task=${TASK_NAME}"
echo "[launch] mode=model4_full_b2_on_vendored_lightwam gpus=${GPU_IDS} num_processes=${NUM_PROCESSES} port=${MAIN_PROCESS_PORT}"
echo "[launch] suite=${SUITE_NAME}"
echo "[launch] run_tag=${RUN_TAG}"
echo "[launch] output_dir=${OUTPUT_DIR}"
echo "[launch] resume=${RESUME}"
echo "[launch] dataset_dir=${DATASET_DIR:-<config default>}"
echo "[launch] dataset_dirs=${DATASET_DIRS:-<config default>}"
echo "[launch] latent_cache_dir=${LATENT_CACHE_DIR:-<config default>}"
echo "[launch] text_embed_cache_dir=${TEXT_EMBED_CACHE_DIR}"
echo "[launch] pretrained_norm_stats=${PRETRAINED_NORM_STATS_PATH} sha256=${PRETRAINED_NORM_STATS_SHA256}"
echo "[launch] warmstart=${MODEL3_WARMSTART_PATH} sha256=${MODEL3_WARMSTART_SHA256}"
echo "[launch] temporal_contract=ratio${ACTION_VIDEO_FREQ_RATIO} long_latents=${LONG_LATENT_FRAMES} short_latents=${SHORT_LATENT_FRAMES} long_actions=${LONG_ACTION_HORIZON}"
echo "[launch] candidates=${CANDIDATE_COUNT} candidate_microbatch=${CANDIDATE_MICROBATCH} action_steps=${ACTION_INFERENCE_STEPS} video_steps=${VIDEO_INFERENCE_STEPS}"
echo "[launch] wandb.project=${WANDB_PROJECT} wandb.name=${WANDB_NAME} wandb.mode=${WANDB_MODE:-offline}"
echo "[launch] batch_size=${BATCH_SIZE} grad_acc=${GRAD_ACC} num_workers=${NUM_WORKERS} eval_every=${EVAL_EVERY}"
echo "[launch] max_steps=${MAX_STEPS} save_every=${SAVE_EVERY} warmup_steps=${WARMUP_STEPS} num_epochs=${NUM_EPOCHS}"
echo "[launch] log_every=${LOG_EVERY}"
echo "[launch] learning_rate=${LEARNING_RATE} lr_scheduler_type=${LR_SCHEDULER_TYPE}"
echo "[launch] losses=long:${LAMBDA_LONG_VIDEO},dynamics:${LAMBDA_DYNAMICS},action:${LAMBDA_ACTION},progress:${LAMBDA_PROGRESS},terminal:${LAMBDA_TERMINAL},rank:${LAMBDA_RANK}"
echo "[launch] gradient_checkpointing=${USE_GRADIENT_CHECKPOINTING}"
echo "[launch] branch_gradient_checkpointing=long_video:${LONG_VIDEO_GRADIENT_CHECKPOINTING},short_dynamics:${SHORT_DYNAMICS_GRADIENT_CHECKPOINTING},observation:${OBSERVATION_GRADIENT_CHECKPOINTING},action_dit:${ACTION_DIT_GRADIENT_CHECKPOINTING}"
echo "[launch] model.loss.action_temporal_weighting.num_prefix_steps=${TEMPORAL_PREFIX_STEPS}"
echo "[launch] model_package=${PROJECT_ROOT}/model4"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" accelerate launch \
  --config_file "${BACKEND_ROOT}/scripts/accelerate_configs/accelerate_zero1_ds.yaml" \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  "${BACKEND_ROOT}/scripts/train.py" \
  "hydra.searchpath=[file://${HYDRA_CONFIG_ROOT}]" \
  "task=${TASK_NAME}" \
  "output_dir=${OUTPUT_DIR}" \
  "resume=${RESUME}" \
  "wandb.enabled=true" \
  "wandb.project=${WANDB_PROJECT}" \
  "wandb.name=${WANDB_NAME}" \
  "wandb.mode=${WANDB_MODE:-offline}" \
  "batch_size=${BATCH_SIZE}" \
  "gradient_accumulation_steps=${GRAD_ACC}" \
  "num_workers=${NUM_WORKERS}" \
  "eval_every=${EVAL_EVERY}" \
  "learning_rate=${LEARNING_RATE}" \
  "lr_scheduler_type=${LR_SCHEDULER_TYPE}" \
  "max_steps=${MAX_STEPS}" \
  "save_every=${SAVE_EVERY}" \
  "warmup_steps=${WARMUP_STEPS}" \
  "num_epochs=${NUM_EPOCHS}" \
  "log_every=${LOG_EVERY}" \
  "parameter_report.enabled=${PARAMETER_REPORT_ENABLED}" \
  "model.mot_checkpoint_mixed_attn=${USE_GRADIENT_CHECKPOINTING}" \
  "model.model3_warmstart_path=${MODEL3_WARMSTART_PATH}" \
  "model.model3_warmstart_sha256=${MODEL3_WARMSTART_SHA256}" \
  "model.video_dit_config.action_conditioned=true" \
  "model.video_dit_config.use_gradient_checkpointing=${USE_GRADIENT_CHECKPOINTING}" \
  "model.action_query_policy_config.use_gradient_checkpointing=${ACTION_DIT_GRADIENT_CHECKPOINTING}" \
  "model.full_b2_config.enabled=true" \
  "model.full_b2_config.action_video_freq_ratio=${ACTION_VIDEO_FREQ_RATIO}" \
  "model.full_b2_config.environment_video_frames=${NUM_FRAMES}" \
  "model.full_b2_config.long_latent_frames=${LONG_LATENT_FRAMES}" \
  "model.full_b2_config.short_latent_frames=${SHORT_LATENT_FRAMES}" \
  "model.full_b2_config.short_video_frames=${SHORT_VIDEO_FRAMES}" \
  "model.full_b2_config.long_action_horizon=${LONG_ACTION_HORIZON}" \
  "model.full_b2_config.candidate_action_horizon=${MODEL4_POLICY_ACTION_HORIZON:-8}" \
  "model.full_b2_config.actions_per_latent_transition=${ACTIONS_PER_LATENT_TRANSITION}" \
  "model.full_b2_config.candidate_count=${CANDIDATE_COUNT}" \
  "model.full_b2_config.candidate_microbatch=${CANDIDATE_MICROBATCH}" \
  "model.full_b2_config.action_inference_steps=${ACTION_INFERENCE_STEPS}" \
  "model.full_b2_config.video_inference_steps=${VIDEO_INFERENCE_STEPS}" \
  "model.full_b2_config.negative_action_offset=${NEGATIVE_ACTION_OFFSET}" \
  "model.full_b2_config.long_video_gradient_checkpointing=${LONG_VIDEO_GRADIENT_CHECKPOINTING}" \
  "model.full_b2_config.short_dynamics_gradient_checkpointing=${SHORT_DYNAMICS_GRADIENT_CHECKPOINTING}" \
  "model.full_b2_config.observation_gradient_checkpointing=${OBSERVATION_GRADIENT_CHECKPOINTING}" \
  "model.loss.lambda_long_video=${LAMBDA_LONG_VIDEO}" \
  "model.loss.lambda_dynamics=${LAMBDA_DYNAMICS}" \
  "model.loss.lambda_action=${LAMBDA_ACTION}" \
  "model.loss.lambda_progress=${LAMBDA_PROGRESS}" \
  "model.loss.lambda_terminal=${LAMBDA_TERMINAL}" \
  "model.loss.lambda_rank=${LAMBDA_RANK}" \
  "model.loss.rank_margin=${RANK_MARGIN}" \
  "model.loss.terminal_positive_weight=${TERMINAL_POSITIVE_WEIGHT}" \
  "model.loss.use_first_frame_residual_video_target=false" \
  "model.loss.action_temporal_weighting.enabled=${TEMPORAL_WEIGHTING_ENABLED}" \
  "model.loss.action_temporal_weighting.num_prefix_steps=${TEMPORAL_PREFIX_STEPS}" \
  "model.loss.action_temporal_weighting.prefix_weight=${TEMPORAL_PREFIX_WEIGHT}" \
  "model.loss.action_temporal_weighting.tail_weight=${TEMPORAL_TAIL_WEIGHT}" \
  "model.wam_adapter.use_wam_adapter=${USE_WAM_ADAPTER}" \
  "model.wam_adapter.freeze_backbone=${FREEZE_BACKBONE}" \
  "model.wam_adapter.remove_original_action_expert=${REMOVE_ORIGINAL_ACTION_EXPERT}" \
  "model.wam_adapter.adapter_layer_indices=${ADAPTER_LAYERS}" \
  "model.wam_adapter.adapter_dim=${ADAPTER_DIM}" \
  "model.wam_adapter.adapter_scale=${ADAPTER_SCALE}" \
  "model.wam_adapter.use_backbone_lora=${USE_BACKBONE_LORA}" \
  "model.wam_adapter.lora_layer_indices=${LORA_LAYER_INDICES}" \
  "model.wam_adapter.lora_target_modules=${LORA_TARGET_MODULES}" \
  "model.wam_adapter.lora_rank=${LORA_RANK}" \
  "model.wam_adapter.lora_alpha=${LORA_ALPHA}" \
  "model.wam_adapter.lora_dropout=${LORA_DROPOUT}" \
  "model.video_backbone_type=wan2_1_t2v" \
  "model.video_backbone_name=Wan-AI/Wan2.1-T2V-1.3B" \
  "model.video_latent_spatial_downsample_factor=2" \
  "model.apply_video_latent_downsample_to_action_branch=false" \
  "timing_breakdown.enabled=false" \
  "timing_breakdown.sync_cuda=false" \
  "train_visualization.enabled=true" \
  "train_visualization.every=500" \
  "train_visualization.fps=8" \
  "train_visualization.tiled=false" \
  "data.train.use_latent_cache=true" \
  "data.train.num_frames=${NUM_FRAMES}" \
  "data.train.action_video_freq_ratio=${ACTION_VIDEO_FREQ_RATIO}" \
  "++data.train.outcome_horizon=${OUTCOME_HORIZON}" \
  "data.train.video_size=${VIDEO_SIZE}" \
  "data.train.pretrained_norm_stats=${PRETRAINED_NORM_STATS_PATH}" \
  "data.train.concat_multi_camera=${CONCAT_MULTI_CAMERA}" \
  "data.train.processor.num_output_cameras=${NUM_OUTPUT_CAMERAS}" \
  "${DATASET_OVERRIDE_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
