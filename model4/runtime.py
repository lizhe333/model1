"""Hydra-facing factory for the top-level model4 package."""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from .models import Model4WAM


def _as_dict(name: str, value: Any, *, required: bool = False) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if value is None:
        if required:
            raise ValueError(f"`{name}` is required for model4.")
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"`{name}` must resolve to a dict, got {type(value)}")
    return dict(value)


def create_model4_wam(
    *,
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    action_query_policy_config,
    full_b2_config,
    outcome_value_head_config,
    model3_warmstart_path: str,
    model3_warmstart_sha256: str,
    video_backbone_type: str = "wan2_2_ti2v",
    video_backbone_name: str | None = None,
    video_latent_spatial_downsample_factor: int = 1,
    apply_video_latent_downsample_to_action_branch: bool = False,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    wam_adapter=None,
    state_fusion_action_expert_config=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> Model4WAM:
    """Build Model4WAM on the clean Light-WAM source vendored under model4."""

    video_dit = _as_dict("video_dit_config", video_dit_config, required=True)
    action_dit = _as_dict("action_dit_config", action_dit_config)
    query_policy = _as_dict(
        "action_query_policy_config",
        action_query_policy_config,
        required=True,
    )
    full_b2 = _as_dict("full_b2_config", full_b2_config, required=True)
    outcome_head = _as_dict(
        "outcome_value_head_config",
        outcome_value_head_config,
        required=True,
    )
    video_schedule = _as_dict("video_scheduler", video_scheduler)
    action_schedule = _as_dict("action_scheduler", action_scheduler, required=True)
    loss_config = _as_dict("loss", loss)
    adapter_config = _as_dict("wam_adapter", wam_adapter)
    legacy_state_fusion = _as_dict(
        "state_fusion_action_expert_config",
        state_fusion_action_expert_config,
    )
    if legacy_state_fusion:
        raise ValueError(
            "Model4 cannot consume a StateFusion action-expert config; "
            "use `action_query_policy_config`."
        )
    if video_dit.get("action_conditioned") is not True:
        raise ValueError("Model4 full B2 requires `video_dit_config.action_conditioned=true`.")

    required_full_b2 = {
        "enabled",
        "action_video_freq_ratio",
        "environment_video_frames",
        "long_latent_frames",
        "short_latent_frames",
        "short_video_frames",
        "long_action_horizon",
        "candidate_action_horizon",
        "actions_per_latent_transition",
        "candidate_count",
        "candidate_microbatch",
        "action_inference_steps",
        "video_inference_steps",
    }
    missing_full_b2 = required_full_b2 - set(full_b2)
    if missing_full_b2:
        raise ValueError(
            "`full_b2_config` is missing required keys: "
            f"{sorted(missing_full_b2)}"
        )
    if not bool(full_b2["enabled"]):
        raise ValueError("Model4 cannot disable the full B2 candidate rollout.")
    if int(full_b2["action_video_freq_ratio"]) != 1:
        raise ValueError("Model4 full B2 requires action_video_freq_ratio=1.")
    if int(full_b2["long_latent_frames"]) != 9:
        raise ValueError("Model4 full B2 requires 9 long-horizon latent frames.")
    if int(full_b2["short_latent_frames"]) != 3:
        raise ValueError("Model4 full B2 requires 3 policy-horizon latent frames.")
    if int(full_b2["long_action_horizon"]) != 32:
        raise ValueError("Model4 full B2 requires a 32-action long horizon.")
    if int(full_b2["candidate_action_horizon"]) != 8:
        raise ValueError("Model4 must retain model3's 8-action proposal horizon.")
    if int(full_b2["actions_per_latent_transition"]) != 4:
        raise ValueError("Model4 requires four actions per latent transition.")
    if not model3_warmstart_path or not model3_warmstart_sha256:
        raise ValueError("Model4 requires the pinned model3 warm-start path and sha256.")

    required_action_schedule = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_schedule = required_action_schedule - set(action_schedule)
    if missing_schedule:
        raise ValueError(
            "`action_scheduler` is missing required keys: "
            f"{sorted(missing_schedule)}"
        )

    temporal_weighting = _as_dict(
        "loss.action_temporal_weighting",
        loss_config.get("action_temporal_weighting"),
    )
    return Model4WAM.from_wan22_pretrained(
        action_query_policy_config=query_policy,
        full_b2_config=full_b2,
        outcome_value_head_config=outcome_head,
        model3_warmstart_path=str(model3_warmstart_path),
        model3_warmstart_sha256=str(model3_warmstart_sha256).lower(),
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        video_backbone_type=video_backbone_type,
        video_backbone_name=video_backbone_name,
        video_latent_spatial_downsample_factor=int(
            video_latent_spatial_downsample_factor
        ),
        apply_video_latent_downsample_to_action_branch=bool(
            apply_video_latent_downsample_to_action_branch
        ),
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=None if proprio_dim is None else int(proprio_dim),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit,
        action_dit_config=action_dit,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_schedule.get("train_shift", 5.0)),
        video_infer_shift=float(video_schedule.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(
            video_schedule.get("num_train_timesteps", 1000)
        ),
        action_train_shift=float(action_schedule["train_shift"]),
        action_infer_shift=float(action_schedule["infer_shift"]),
        action_num_train_timesteps=int(action_schedule["num_train_timesteps"]),
        loss_lambda_long_video=float(loss_config.get("lambda_long_video", 1.0)),
        loss_lambda_dynamics=float(loss_config.get("lambda_dynamics", 1.0)),
        loss_lambda_action=float(loss_config.get("lambda_action", 1.0)),
        loss_lambda_progress=float(loss_config.get("lambda_progress", 0.25)),
        loss_lambda_terminal=float(loss_config.get("lambda_terminal", 0.1)),
        loss_lambda_rank=float(loss_config.get("lambda_rank", 0.1)),
        rank_margin=float(loss_config.get("rank_margin", 0.2)),
        terminal_positive_weight=float(
            loss_config.get("terminal_positive_weight", 8.0)
        ),
        use_first_frame_residual_video_target=bool(
            loss_config.get("use_first_frame_residual_video_target", False)
        ),
        action_temporal_weighting_enabled=bool(
            temporal_weighting.get("enabled", False)
        ),
        action_temporal_weighting_num_prefix_steps=temporal_weighting.get(
            "num_prefix_steps"
        ),
        action_temporal_weighting_prefix_weight=float(
            temporal_weighting.get("prefix_weight", 1.0)
        ),
        action_temporal_weighting_tail_weight=float(
            temporal_weighting.get("tail_weight", 1.0)
        ),
        wam_adapter=adapter_config,
    )
