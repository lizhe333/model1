"""Fail-fast checks for the scientific and runtime model4 contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import Model4Config


class ContractError(ValueError):
    """Raised when a launch would no longer represent the model4 method."""


def _require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_contract(config: Model4Config, *, check_paths: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    initialization = config.initialization
    architecture = config.architecture
    data = config.data
    loss = config.loss
    training = config.training
    evaluation = config.evaluation

    _require(config.track_id == "model4", "track_id must be model4", errors)
    _require(
        config.backend.hydra_model == "model4_full_b2",
        "backend Hydra model must be model4_full_b2",
        errors,
    )
    _require(
        config.backend.repo == config.project_root / "model4/third_party/light_wam",
        "backend source must be the Light-WAM copy owned by model4",
        errors,
    )
    _require(
        config.backend.train_script.parent == config.project_root / "model4/scripts",
        "training launcher must be owned by model4",
        errors,
    )
    _require(data.camera_keys == ("image", "wrist_image"), "dual camera order must be image,wrist_image", errors)
    _require(data.camera_resolution == (224, 224), "each camera must be 224x224", errors)
    _require(data.concat_multi_camera == "horizontal", "camera concatenation must be horizontal", errors)
    _require(data.num_frames == 33, "video/action window must contain 33 environment frames", errors)
    _require(
        data.action_video_freq_ratio == 1,
        "full B2 requires action/video frequency ratio 1",
        errors,
    )
    _require(
        "ratio1" in data.latent_cache_dir.name,
        "model4 must use a distinct ratio-1 latent cache directory",
        errors,
    )
    _require(data.video_action_horizon == 32, "the future-video window must retain 32 action transitions", errors)
    _require(data.policy_action_horizon == 8, "model4 must preserve model3's 8-step action chunk", errors)
    _require(
        len(data.pretrained_norm_stats_sha256) == 64
        and all(
            character in "0123456789abcdef"
            for character in data.pretrained_norm_stats_sha256
        ),
        "pinned normalization-stats sha256 must contain 64 hex characters",
        errors,
    )

    _require(architecture.parent_track == "model3", "model4 parent_track must be model3", errors)
    _require(
        architecture.design_lineage == "full_b2_action_conditioned_planning",
        "model4 must declare the full B2 planning lineage",
        errors,
    )
    _require(
        architecture.conditioner_type == "layerwise_recurrent_action_query",
        "model4 must use the recurrent layer-wise action-query conditioner",
        errors,
    )
    _require(not architecture.uses_state_fusion, "StateFusion is not the model4 conditioner", errors)
    _require(architecture.video_backbone == "Wan-AI/Wan2.1-T2V-1.3B", "unexpected Video-DiT backbone", errors)
    _require(architecture.freeze_backbone, "base Wan weights must stay frozen", errors)
    _require(architecture.use_backbone_lora, "Wan LoRA must be enabled", errors)
    _require(architecture.lora_rank == 64, "Wan LoRA rank must be 64", errors)
    _require(architecture.lora_layers == tuple(range(30)), "Wan LoRA must cover all 30 blocks", errors)
    _require(architecture.hidden_state_layers == (8, 16, 24), "action queries must consume Wan layers 8,16,24", errors)
    _require(architecture.adapter_layers == architecture.hidden_state_layers, "adapter and hidden-state layers must align", errors)
    _require(architecture.action_query_count == 64, "model4 must preserve 64 VLA action queries", errors)
    _require(architecture.action_query_hidden_dim == 512, "action-query width must be 512", errors)
    _require(architecture.action_query_heads == 8, "action-query attention must use 8 heads", errors)
    _require(architecture.action_query_bridge_depth > 0, "action-query bridge depth must be positive", errors)
    _require(architecture.action_decoder == "vla_query_dit_flow", "action decoder must be VLA-query-conditioned flow", errors)
    _require(architecture.action_dit_layers == 16, "action DiT must have 16 layers", errors)
    _require(architecture.action_dit_hidden_dim == 512, "action DiT width must be 512", errors)
    _require(architecture.future_video_flow_loss, "future video flow loss must be enabled", errors)
    _require(architecture.action_flow_loss, "action flow loss must be enabled", errors)
    _require(
        not architecture.uses_privileged_future_latent_as_input,
        "expert future latent cannot be an online policy input",
        errors,
    )
    _require(
        architecture.action_conditioned_video_dit,
        "candidate actions must condition the Wan Video-DiT",
        errors,
    )
    _require(
        architecture.full_video_dit_candidate_rollout,
        "online candidates must use the full Wan Video-DiT rollout",
        errors,
    )
    _require(architecture.outcome_value_head, "OutcomeValueHead must be enabled", errors)
    sampled_video_frames = (
        (data.num_frames - 1) // data.action_video_freq_ratio + 1
        if data.action_video_freq_ratio > 0
        else -1
    )
    expected_long_latent_frames = (sampled_video_frames - 1) // 4 + 1
    _require(
        architecture.long_latent_frames == expected_long_latent_frames == 9,
        "ratio-1 33-frame windows must produce 9 Wan VAE latent frames",
        errors,
    )
    _require(
        architecture.short_latent_frames == 3,
        "the 8-action policy rollout must contain current + 2 future latent frames",
        errors,
    )
    _require(
        architecture.long_action_horizon == data.video_action_horizon == 32,
        "long dynamics must consume all 32 actions",
        errors,
    )
    _require(
        architecture.actions_per_latent_transition == 4,
        "ratio-1 Wan VAE dynamics require four actions per latent transition",
        errors,
    )
    expected_short_frames = (
        data.policy_action_horizon // architecture.actions_per_latent_transition + 1
        if architecture.actions_per_latent_transition > 0
        else -1
    )
    _require(
        architecture.short_latent_frames == expected_short_frames,
        "short latent horizon is not aligned to the 8-action policy horizon",
        errors,
    )
    _require(architecture.candidate_count == 4, "formal B2 launch requires K=4 candidates", errors)
    _require(
        architecture.candidate_microbatch == 1,
        "formal B2 launch starts with candidate_microbatch=1",
        errors,
    )
    _require(architecture.action_inference_steps == 10, "formal B2 action rollout requires 10 steps", errors)
    _require(architecture.video_inference_steps == 10, "formal B2 video rollout requires 10 steps", errors)

    _require(initialization.require_model3_warmstart, "the initial model4 run must warm-start from model3", errors)
    _require(
        len(initialization.model3_checkpoint_sha256) == 64
        and all(
            character in "0123456789abcdef"
            for character in initialization.model3_checkpoint_sha256
        ),
        "model3 warm-start sha256 must contain 64 hex characters",
        errors,
    )
    _require(
        initialization.model3_checkpoint.name == "step_035000.pt",
        "the pinned initial warm start must be model3 step_035000.pt",
        errors,
    )

    weighted_losses = {
        "long video": loss.lambda_long_video,
        "short dynamics": loss.lambda_dynamics,
        "action": loss.lambda_action,
        "progress": loss.lambda_progress,
        "terminal": loss.lambda_terminal,
        "rank": loss.lambda_rank,
    }
    for loss_name, weight in weighted_losses.items():
        _require(weight > 0.0, f"{loss_name} loss weight must be positive", errors)
    _require(loss.rank_margin > 0.0, "pairwise rank margin must be positive", errors)
    _require(
        loss.terminal_positive_weight >= 1.0,
        "terminal positive weight must compensate for the sparse proxy",
        errors,
    )

    _require(training.gpu_ids == (0, 1, 2, 3), "formal Spatial training must use GPUs 0,1,2,3", errors)
    _require(training.num_processes == len(training.gpu_ids), "one process per configured GPU is required", errors)
    _require(training.max_steps >= 60_000, "formal training must run for at least 60000 steps", errors)
    _require(training.batch_size > 0 and training.gradient_accumulation_steps > 0, "invalid effective batch", errors)
    _require(training.batch_size == 8, "tuned full B2 profile requires per-GPU batch 8", errors)
    _require(training.gradient_accumulation_steps == 2, "tuned full B2 profile requires gradient accumulation 2", errors)
    _require(
        training.batch_size
        * training.gradient_accumulation_steps
        * training.num_processes
        == 64,
        "formal full B2 training must preserve effective global batch 64",
        errors,
    )
    checkpointing = training.gradient_checkpointing
    _require(not checkpointing.long_video, "tuned profile disables long-video checkpointing", errors)
    _require(checkpointing.short_dynamics, "tuned profile checkpoints short dynamics", errors)
    _require(not checkpointing.observation, "tuned profile disables observation checkpointing", errors)
    _require(not checkpointing.action_dit, "tuned profile disables Action-DiT checkpointing", errors)
    _require(evaluation.suite == "libero_spatial", "primary evaluation suite must be libero_spatial", errors)
    _require(evaluation.tasks == 10, "Spatial evaluation must cover all 10 tasks", errors)
    _require(evaluation.trials_per_task == 50, "primary evaluation needs 50 trials per task", errors)
    _require(evaluation.min_success_rate >= 0.90, "success threshold cannot be below 90%", errors)
    _require(
        evaluation.num_inference_steps == architecture.action_inference_steps,
        "evaluation action-flow steps must match the formal B2 contract",
        errors,
    )

    checked_paths: list[Path] = []
    if check_paths:
        checked_paths = [
            config.backend.repo,
            config.backend.train_script,
            config.backend.checkpoint_root,
            config.backend.hf_datasets_cache,
            initialization.model3_checkpoint,
            config.data.dataset_dir,
            config.data.latent_cache_dir,
            config.data.text_embedding_cache_dir,
            config.data.pretrained_norm_stats,
        ]
        for path in checked_paths:
            _require(path.exists(), f"required path does not exist: {path}", errors)

        if initialization.model3_checkpoint.is_file():
            actual_sha256 = _sha256(initialization.model3_checkpoint)
            _require(
                actual_sha256 == initialization.model3_checkpoint_sha256,
                "model3 warm-start checkpoint sha256 does not match the pinned identity",
                errors,
            )

        if config.data.pretrained_norm_stats.is_file():
            actual_norm_stats_sha256 = _sha256(config.data.pretrained_norm_stats)
            _require(
                actual_norm_stats_sha256 == data.pretrained_norm_stats_sha256,
                "normalization-stats sha256 does not match the pinned Model3 identity",
                errors,
            )

        latent_meta_path = config.data.latent_cache_dir / "meta.json"
        latent_index_path = config.data.latent_cache_dir / "index.pt"
        _require(
            latent_index_path.is_file(),
            f"latent cache index does not exist: {latent_index_path}",
            errors,
        )
        if latent_meta_path.is_file():
            try:
                latent_meta = json.loads(latent_meta_path.read_text(encoding="utf-8"))
                latent_data_meta = latent_meta.get("data_train", {})
                _require(
                    int(latent_data_meta.get("action_video_freq_ratio", -1)) == 1,
                    "latent cache metadata must record action_video_freq_ratio=1",
                    errors,
                )
                _require(
                    int(latent_data_meta.get("num_frames", -1)) == data.num_frames,
                    "latent cache metadata num_frames does not match model4",
                    errors,
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"invalid latent cache metadata {latent_meta_path}: {exc}")
        elif config.data.latent_cache_dir.exists():
            errors.append(f"latent cache metadata does not exist: {latent_meta_path}")

    if errors:
        raise ContractError("Model4 contract validation failed:\n- " + "\n- ".join(errors))
    return {
        "passed": True,
        "track_id": config.track_id,
        "checked_paths": [str(path) for path in checked_paths],
        "initialization": asdict(initialization),
        "architecture": asdict(architecture),
        "data": asdict(data),
        "loss": asdict(loss),
        "training": asdict(training),
        "evaluation": asdict(evaluation),
    }
