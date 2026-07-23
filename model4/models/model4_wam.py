"""Model4: the model3 policy plus full action-conditioned Wan planning."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from model4.third_party.light_wam.src.lightwam.models.wan22.helpers.loader import (
    apply_video_backbone_preset,
    load_wan_video_components,
    resolve_video_backbone_type,
    sync_action_dit_config_with_video_backbone,
)
from model4.third_party.light_wam.src.lightwam.models.wan22.lightwam import (
    DisabledActionExpert,
    LightWAM,
)
from model4.third_party.light_wam.src.lightwam.models.wan22.mot import MoT
from model4.third_party.light_wam.src.lightwam.utils.logging_config import get_logger

from .model4_vla_query_dit_action_expert import Model4VLAQueryDiTActionExpert
from .outcome_value_head import OutcomeValueHead


logger = get_logger(__name__)


class Model4WAM(LightWAM):
    """Model3-compatible proposal policy with a full B2 causal decision loop."""

    method_id = Model4VLAQueryDiTActionExpert.method_id
    architecture_version = "model4_full_b2_v1"
    model3_method_id = "model3_vla_recurrent_query_flow_v1"
    model3_class_name = "Model3WAM"

    @staticmethod
    def _normalize_full_b2_config(config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict) or not config:
            raise ValueError("Model4 requires a non-empty `full_b2_config`.")
        defaults = {
            "action_video_freq_ratio": 1,
            "environment_video_frames": 33,
            "long_latent_frames": 9,
            "long_action_horizon": 32,
            "short_video_frames": 9,
            "short_latent_frames": 3,
            "candidate_action_horizon": 8,
            "candidate_count": 4,
            "candidate_microbatch": 1,
            "video_inference_steps": 10,
            "negative_action_offset": 0.25,
            "long_video_gradient_checkpointing": True,
            "short_dynamics_gradient_checkpointing": True,
            "observation_gradient_checkpointing": True,
        }
        normalized = dict(defaults)
        normalized.update(config)
        integer_fields = (
            "action_video_freq_ratio",
            "environment_video_frames",
            "long_latent_frames",
            "long_action_horizon",
            "short_video_frames",
            "short_latent_frames",
            "candidate_action_horizon",
            "candidate_count",
            "candidate_microbatch",
            "video_inference_steps",
        )
        for key in integer_fields:
            normalized[key] = int(normalized[key])
            if normalized[key] <= 0:
                raise ValueError(f"`full_b2_config.{key}` must be positive.")
        normalized["negative_action_offset"] = float(
            normalized["negative_action_offset"]
        )
        for key in (
            "long_video_gradient_checkpointing",
            "short_dynamics_gradient_checkpointing",
            "observation_gradient_checkpointing",
        ):
            normalized[key] = bool(normalized[key])
        if normalized["negative_action_offset"] <= 0.0:
            raise ValueError("`full_b2_config.negative_action_offset` must be positive.")

        if normalized["action_video_freq_ratio"] != 1:
            raise ValueError(
                "Full B2 requires action_video_freq_ratio=1; the ratio=4 cache cannot "
                "align an eight-action candidate with two future latent transitions."
            )
        if normalized["environment_video_frames"] != 33:
            raise ValueError("Full B2 long training requires 33 environment video frames.")
        if normalized["long_latent_frames"] != 9:
            raise ValueError("Full B2 long training requires 9 VAE latent frames.")
        if normalized["long_action_horizon"] != 32:
            raise ValueError("Full B2 long training requires 32 actions.")
        if normalized["short_video_frames"] != 9:
            raise ValueError("Full B2 short dynamics requires 9 environment video frames.")
        if normalized["short_latent_frames"] != 3:
            raise ValueError("Full B2 short dynamics requires 3 VAE latent frames.")
        long_actions_per_transition = normalized["long_action_horizon"] // (
            normalized["long_latent_frames"] - 1
        )
        short_actions_per_transition = normalized["candidate_action_horizon"] // (
            normalized["short_latent_frames"] - 1
        )
        if (
            normalized["long_action_horizon"]
            % (normalized["long_latent_frames"] - 1)
            or normalized["candidate_action_horizon"]
            % (normalized["short_latent_frames"] - 1)
            or long_actions_per_transition != 4
            or short_actions_per_transition != 4
        ):
            raise ValueError(
                "Both long and short dynamics must expose exactly four actions per "
                "future latent transition."
            )
        return normalized

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        action_query_policy_config: dict[str, Any],
        full_b2_config: dict[str, Any],
        outcome_value_head_config: dict[str, Any],
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        video_backbone_type: str = "wan2_1_t2v",
        video_backbone_name: str | None = None,
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        video_latent_spatial_downsample_factor: int = 1,
        apply_video_latent_downsample_to_action_branch: bool = False,
        loss_lambda_long_video: float = 1.0,
        loss_lambda_dynamics: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_progress: float = 0.25,
        loss_lambda_terminal: float = 0.1,
        loss_lambda_rank: float = 0.25,
        rank_margin: float = 0.2,
        terminal_positive_weight: float = 8.0,
        use_first_frame_residual_video_target: bool = False,
        action_temporal_weighting_enabled: bool = False,
        action_temporal_weighting_num_prefix_steps: Optional[int] = None,
        action_temporal_weighting_prefix_weight: float = 1.0,
        action_temporal_weighting_tail_weight: float = 1.0,
        wam_adapter: dict[str, Any] | None = None,
        model3_warmstart_path: str | None = None,
        model3_warmstart_sha256: str | None = None,
    ) -> "Model4WAM":
        if video_dit_config is None or "text_dim" not in video_dit_config:
            raise ValueError("Model4 requires `video_dit_config` with `text_dim`.")
        if video_dit_config.get("action_conditioned") is not True:
            raise ValueError("Model4 requires `video_dit_config.action_conditioned=true`.")
        if video_dit_config.get("video_attention_mask_mode") != "first_frame_causal":
            raise ValueError(
                "Model4 requires `video_attention_mask_mode=first_frame_causal`."
            )
        if not isinstance(action_query_policy_config, dict) or not action_query_policy_config:
            raise ValueError("Model4 requires a non-empty `action_query_policy_config`.")
        if not isinstance(outcome_value_head_config, dict):
            raise ValueError("`outcome_value_head_config` must be a dict.")
        if use_first_frame_residual_video_target:
            raise ValueError(
                "Full B2 scores clean future latents and does not support residual video targets."
            )

        b2_config = cls._normalize_full_b2_config(dict(full_b2_config))
        if int(action_query_policy_config.get("action_horizon", -1)) != int(
            b2_config["candidate_action_horizon"]
        ):
            raise ValueError(
                "Action policy horizon must equal full_b2_config.candidate_action_horizon."
            )
        loss_values = {
            "lambda_long_video": loss_lambda_long_video,
            "lambda_dynamics": loss_lambda_dynamics,
            "lambda_action": loss_lambda_action,
            "lambda_progress": loss_lambda_progress,
            "lambda_terminal": loss_lambda_terminal,
            "lambda_rank": loss_lambda_rank,
        }
        for name, value in loss_values.items():
            if float(value) < 0.0:
                raise ValueError(f"`{name}` must be non-negative.")
        if any(float(value) == 0.0 for value in loss_values.values()):
            raise ValueError("The full B2 launch requires all six loss weights to be non-zero.")
        if rank_margin <= 0.0 or terminal_positive_weight <= 0.0:
            raise ValueError("rank_margin and terminal_positive_weight must be positive.")

        resolved_backbone_type = resolve_video_backbone_type(video_backbone_type)
        video_dit_config = apply_video_backbone_preset(
            dit_config=dict(video_dit_config),
            video_backbone_type=resolved_backbone_type,
        )
        action_dit_config = sync_action_dit_config_with_video_backbone(
            action_dit_config={} if action_dit_config is None else dict(action_dit_config),
            video_dit_config=video_dit_config,
        )
        adapter_config = {} if wam_adapter is None else dict(wam_adapter)
        use_wam_adapter = bool(adapter_config.get("use_wam_adapter", False))
        remove_original_action_expert = bool(
            adapter_config.get("remove_original_action_expert", False)
        )
        if not use_wam_adapter or not remove_original_action_expert:
            raise ValueError(
                "Model4 requires `use_wam_adapter=true` and "
                "`remove_original_action_expert=true`."
            )

        video_dit_config["use_wam_adapter"] = True
        video_dit_config["adapter_layer_indices"] = adapter_config.get(
            "adapter_layer_indices"
        )
        video_dit_config["adapter_dim"] = int(adapter_config.get("adapter_dim", 128))
        video_dit_config["adapter_scale"] = float(adapter_config.get("adapter_scale", 1.0))
        use_backbone_lora = bool(adapter_config.get("use_backbone_lora", False))
        if use_backbone_lora:
            video_dit_config["use_backbone_lora"] = True
            video_dit_config["lora_layer_indices"] = adapter_config.get(
                "lora_layer_indices"
            )
            video_dit_config["lora_target_modules"] = adapter_config.get(
                "lora_target_modules",
                ["ffn.0", "ffn.2"],
            )
            video_dit_config["lora_rank"] = int(adapter_config.get("lora_rank", 16))
            video_dit_config["lora_alpha"] = float(adapter_config.get("lora_alpha", 16.0))
            video_dit_config["lora_dropout"] = float(
                adapter_config.get("lora_dropout", 0.0)
            )

        components = load_wan_video_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            video_backbone_type=resolved_backbone_type,
            video_backbone_name=video_backbone_name,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )
        video_expert = components.dit
        adapter_layers = tuple(getattr(video_expert, "adapter_layer_indices", ()))
        if not adapter_layers:
            raise ValueError("Model4 requires at least one Wan adapter layer.")
        if not bool(getattr(video_expert, "action_conditioned", False)):
            raise RuntimeError("The loaded Model4 Wan backbone is not action conditioned.")

        action_policy = Model4VLAQueryDiTActionExpert(
            video_hidden_dim=int(video_dit_config["hidden_dim"]),
            action_dim=int(action_dit_config["action_dim"]),
            num_fusion_layers=len(adapter_layers),
            proprio_dim=proprio_dim,
            **dict(action_query_policy_config),
        ).to(device=device, dtype=torch_dtype)
        action_expert = DisabledActionExpert(
            action_dim=int(action_dit_config["action_dim"])
        )
        mot = MoT(
            mixtures={"video": video_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_backbone_type=resolved_backbone_type,
            video_latent_spatial_downsample_factor=video_latent_spatial_downsample_factor,
            apply_video_latent_downsample_to_action_branch=(
                apply_video_latent_downsample_to_action_branch
            ),
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_long_video,
            loss_lambda_action=loss_lambda_action,
            use_first_frame_residual_video_target=False,
            action_temporal_weighting_enabled=action_temporal_weighting_enabled,
            action_temporal_weighting_num_prefix_steps=(
                action_temporal_weighting_num_prefix_steps
            ),
            action_temporal_weighting_prefix_weight=action_temporal_weighting_prefix_weight,
            action_temporal_weighting_tail_weight=action_temporal_weighting_tail_weight,
            use_wam_adapter=use_wam_adapter,
            freeze_backbone=bool(adapter_config.get("freeze_backbone", True)),
            remove_original_action_expert=remove_original_action_expert,
            state_fusion_action_expert=action_policy,
        )

        derived_outcome_fields = {
            "latent_channels": int(video_dit_config["out_dim"]),
            "query_dim": int(action_policy.query_encoder.query_dim),
        }
        head_config = dict(outcome_value_head_config)
        for name, expected in derived_outcome_fields.items():
            if name in head_config and int(head_config[name]) != expected:
                raise ValueError(
                    f"outcome_value_head_config.{name}={head_config[name]} does not "
                    f"match the model-derived value {expected}."
                )
            head_config[name] = expected
        model.outcome_value_head = OutcomeValueHead(**head_config).to(
            device=device,
            dtype=torch_dtype,
        )
        model.full_b2_config = b2_config
        model.loss_lambda_long_video = float(loss_lambda_long_video)
        model.loss_lambda_dynamics = float(loss_lambda_dynamics)
        model.loss_lambda_action = float(loss_lambda_action)
        model.loss_lambda_progress = float(loss_lambda_progress)
        model.loss_lambda_terminal = float(loss_lambda_terminal)
        model.loss_lambda_rank = float(loss_lambda_rank)
        model.rank_margin = float(rank_margin)
        model.terminal_positive_weight = float(terminal_positive_weight)
        model.model3_warmstart_identity: dict[str, Any] | None = None
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": "NOT_INSTANTIATED_FOR_MODEL4",
            "action_dit_pretrained_path": action_dit_pretrained_path,
        }
        if model3_warmstart_path:
            model.load_model3_warmstart(
                model3_warmstart_path,
                expected_sha256=model3_warmstart_sha256,
            )
        elif model3_warmstart_sha256:
            raise ValueError("model3_warmstart_sha256 requires model3_warmstart_path.")
        return model

    @property
    def action_policy(self) -> Model4VLAQueryDiTActionExpert:
        expert = self.state_fusion_action_expert
        if not isinstance(expert, Model4VLAQueryDiTActionExpert):
            raise RuntimeError(
                "Model4WAM requires Model4VLAQueryDiTActionExpert; "
                f"got {type(expert).__name__ if expert is not None else None}."
            )
        return expert

    def configure_trainable_modules(self):
        _ = self.action_policy
        super().configure_trainable_modules()
        action_embedding = getattr(self.video_expert, "action_embedding", None)
        if action_embedding is None:
            raise RuntimeError("Model4 requires the Wan action embedding.")
        action_embedding.train()
        action_embedding.requires_grad_(True)
        self.outcome_value_head.train()
        self.outcome_value_head.requires_grad_(True)

    def build_inputs(self, sample, tiled: bool = False):
        inputs = super().build_inputs(sample, tiled=tiled)
        proprio = sample.get("proprio")
        if self.proprio_dim is None:
            inputs["proprio"] = None
        else:
            if proprio is None or proprio.ndim != 3:
                raise ValueError("Model4 requires `proprio` with shape [B, T, D].")
            inputs["proprio"] = proprio[:, 0].to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )

        batch_size = int(inputs["input_latents"].shape[0])
        for key in ("demo_progress_target", "terminal_within_horizon"):
            target = sample.get(key)
            if target is None:
                raise ValueError(f"Model4 training requires sample[{key!r}].")
            if not isinstance(target, torch.Tensor):
                target = torch.as_tensor(target)
            if target.ndim == 0:
                target = target.unsqueeze(0)
            if target.ndim == 2 and int(target.shape[1]) == 1:
                target = target.squeeze(1)
            if target.ndim != 1 or int(target.shape[0]) != batch_size:
                raise ValueError(
                    f"sample[{key!r}] must collate to [B], got {tuple(target.shape)}."
                )
            inputs[key] = target.to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )
        return inputs

    def _build_action_layer_states(
        self,
        *,
        observation_latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> list[dict[str, Any]]:
        if observation_latents.ndim != 5 or observation_latents.shape[2] != 1:
            raise ValueError(
                "Model4 action conditioning requires [B, C, 1, H, W] observation latents."
            )
        timestep_video = torch.zeros(
            (observation_latents.shape[0],),
            dtype=observation_latents.dtype,
            device=observation_latents.device,
        )
        video_pre = self._build_action_observation_video_pre(
            observation_latents=observation_latents,
            timestep_video=timestep_video,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        backbone_timing = self._timing_start()
        _ = self.video_expert.forward_backbone(
            video_pre,
            use_gradient_checkpointing=bool(
                self.full_b2_config["observation_gradient_checkpointing"]
            ),
        )
        self._timing_end("action_backbone", backbone_timing)
        return self._build_multilayer_action_fusion_inputs()

    @staticmethod
    def _repeat_batch(tensor: torch.Tensor, repeats: int) -> torch.Tensor:
        if repeats <= 0:
            raise ValueError("repeats must be positive")
        return tensor.repeat_interleave(repeats, dim=0)

    def _validate_training_contract(self, inputs: dict[str, Any]) -> None:
        input_latents = inputs["input_latents"]
        action = inputs["action"]
        expected_latents = int(self.full_b2_config["long_latent_frames"])
        expected_actions = int(self.full_b2_config["long_action_horizon"])
        if input_latents.ndim != 5 or int(input_latents.shape[2]) != expected_latents:
            raise ValueError(
                f"Model4 requires cached latents [B,C,{expected_latents},H,W]; "
                f"got {tuple(input_latents.shape)}. Use the ratio=1 cache."
            )
        if action.ndim != 3 or int(action.shape[1]) != expected_actions:
            raise ValueError(
                f"Model4 requires actions [B,{expected_actions},A], got {tuple(action.shape)}."
            )
        image_is_pad = inputs["image_is_pad"]
        expected_video_frames = int(self.full_b2_config["environment_video_frames"])
        if image_is_pad is not None and int(image_is_pad.shape[1]) != expected_video_frames:
            raise ValueError(
                f"Model4 requires image_is_pad [B,{expected_video_frames}], "
                f"got {tuple(image_is_pad.shape)}."
            )
        if inputs["first_frame_latents"] is None:
            raise ValueError("Model4 requires the first-frame-clamped Wan latent path.")

    def _weighted_video_loss(
        self,
        *,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        timestep_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        pred_future = pred_video[:, :, 1:]
        target_future = target_video[:, :, 1:]
        per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_future,
            target_video=target_future,
            image_is_pad=image_is_pad,
            include_initial_video_step=False,
        )
        weight = self.train_video_scheduler.training_weight(timestep_video).to(
            device=per_sample.device,
            dtype=per_sample.dtype,
        )
        return (per_sample * weight).mean()

    def _build_negative_actions(self, positive_actions: torch.Tensor) -> torch.Tensor:
        if positive_actions.ndim != 3:
            raise ValueError("positive_actions must be [B,T,A]")
        if int(positive_actions.shape[0]) > 1:
            negative = torch.roll(positive_actions.detach(), shifts=1, dims=0)
        else:
            negative = torch.roll(positive_actions.detach(), shifts=1, dims=1)
        negative = negative.clone()
        translation_dims = min(3, int(negative.shape[2]))
        direction = torch.tensor(
            [1.0, -1.0, 1.0],
            device=negative.device,
            dtype=negative.dtype,
        )[:translation_dims]
        negative[..., :translation_dims] = (
            negative[..., :translation_dims]
            + float(self.full_b2_config["negative_action_offset"]) * direction
        )
        return negative.clamp(min=-1.5, max=1.5)

    def training_loss(self, sample, tiled: bool = False):
        """Optimize the inherited proposal and both full Wan dynamics paths."""

        self._reset_timing_breakdown()
        total_timing = self._timing_start()
        inputs = self.build_inputs(sample, tiled=tiled)
        self._validate_training_contract(inputs)

        input_latents = inputs["input_latents"]
        video_supervision = self._build_video_training_supervision_latents(input_latents)
        batch_size = int(input_latents.shape[0])
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        image_is_pad = inputs["image_is_pad"]
        fuse_flag = inputs["fuse_vae_embedding_in_latents"]
        first_frame_latents = inputs["first_frame_latents"]

        long_timestep = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=video_supervision.dtype,
        )
        long_targets = self._prepare_video_training_targets(
            video_supervision_latents=video_supervision,
            timestep_video=long_timestep,
            first_frame_latents=first_frame_latents,
        )
        pred_long_video = self._predict_video_only(
            latents_video=long_targets["latents_video"],
            timestep_video=long_timestep,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=fuse_flag,
            apply_spatial_downsample=long_targets["apply_spatial_downsample"],
            restore_spatial_resolution=long_targets["restore_spatial_resolution"],
            use_gradient_checkpointing=bool(
                self.full_b2_config["long_video_gradient_checkpointing"]
            ),
        )
        loss_long_video = self._weighted_video_loss(
            pred_video=pred_long_video,
            target_video=long_targets["target_video"],
            timestep_video=long_timestep,
            image_is_pad=image_is_pad,
        )

        policy_horizon = int(self.action_policy.training_action_horizon)
        short_latent_frames = int(self.full_b2_config["short_latent_frames"])
        short_video_frames = int(self.full_b2_config["short_video_frames"])
        positive_actions = action[:, :policy_horizon]
        negative_actions = self._build_negative_actions(positive_actions)
        negative_action_gap = (
            positive_actions.detach().float() - negative_actions.detach().float()
        ).abs().mean()
        short_supervision = video_supervision[:, :, :short_latent_frames]
        short_timestep = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=short_supervision.dtype,
        )
        short_targets = self._prepare_video_training_targets(
            video_supervision_latents=short_supervision,
            timestep_video=short_timestep,
            first_frame_latents=first_frame_latents,
        )
        pair_latents = torch.cat(
            [short_targets["latents_video"], short_targets["latents_video"]],
            dim=0,
        )
        pair_timestep = torch.cat([short_timestep, short_timestep], dim=0)
        pair_context = torch.cat([context, context], dim=0)
        pair_context_mask = torch.cat([context_mask, context_mask], dim=0)
        pair_actions = torch.cat([positive_actions, negative_actions], dim=0)
        pred_short_pair = self._predict_video_only(
            latents_video=pair_latents,
            timestep_video=pair_timestep,
            context=pair_context,
            context_mask=pair_context_mask,
            action=pair_actions,
            fuse_vae_embedding_in_latents=fuse_flag,
            apply_spatial_downsample=short_targets["apply_spatial_downsample"],
            restore_spatial_resolution=short_targets["restore_spatial_resolution"],
            use_gradient_checkpointing=bool(
                self.full_b2_config["short_dynamics_gradient_checkpointing"]
            ),
        )
        short_image_is_pad = (
            None if image_is_pad is None else image_is_pad[:, :short_video_frames]
        )
        loss_dynamics = self._weighted_video_loss(
            pred_video=pred_short_pair[:batch_size],
            target_video=short_targets["target_video"],
            timestep_video=short_timestep,
            image_is_pad=short_image_is_pad,
        )

        observation_latents = first_frame_latents
        layer_states = self._build_action_layer_states(
            observation_latents=observation_latents,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        query_memory, _ = self.action_policy.encode_queries(
            layer_states,
            inputs["proprio"],
        )
        action_noise = torch.randn_like(positive_actions)
        action_timestep = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=positive_actions.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(
            positive_actions,
            action_noise,
            action_timestep,
        )
        target_action_velocity = self.train_action_scheduler.training_target(
            positive_actions,
            action_noise,
            action_timestep,
        )
        pred_action_velocity = self.action_policy.predict_velocity_from_queries(
            query_memory,
            noisy_action,
            action_timestep,
        )
        action_is_pad = inputs["action_is_pad"]
        if action_is_pad is not None:
            action_is_pad = action_is_pad[:, :policy_horizon]
        action_per_sample = self._compute_action_loss_per_sample(
            pred_action=pred_action_velocity,
            target_action=target_action_velocity,
            action_is_pad=action_is_pad,
        )
        action_weight = self.train_action_scheduler.training_weight(action_timestep).to(
            device=action_per_sample.device,
            dtype=action_per_sample.dtype,
        )
        loss_action = (action_per_sample * action_weight).mean()

        clean_short_pair = self._estimate_clean_video_latents(
            noisy_latents=pair_latents,
            flow_prediction=pred_short_pair,
            timestep_video=pair_timestep,
        )
        future_short_pair = clean_short_pair[:, :, 1:]
        candidate_future_latent_gap = (
            future_short_pair[:batch_size].detach().float()
            - future_short_pair[batch_size:].detach().float()
        ).abs().mean()
        pair_query_memory = torch.cat([query_memory, query_memory], dim=0)
        outcome = self.outcome_value_head(
            future_latents=future_short_pair,
            query_memory=pair_query_memory,
        )
        progress_target = inputs["demo_progress_target"].clamp(0.0, 1.0)
        terminal_target = inputs["terminal_within_horizon"].clamp(0.0, 1.0)
        loss_progress = F.binary_cross_entropy_with_logits(
            outcome["progress_logit"][:batch_size].float(),
            progress_target,
        )
        loss_terminal = F.binary_cross_entropy_with_logits(
            outcome["terminal_logit"][:batch_size].float(),
            terminal_target,
            pos_weight=torch.tensor(
                self.terminal_positive_weight,
                device=terminal_target.device,
                dtype=terminal_target.dtype,
            ),
        )
        positive_score = outcome["score"][:batch_size]
        negative_score = outcome["score"][batch_size:]
        loss_rank = F.relu(self.rank_margin - (positive_score - negative_score)).mean()

        loss_total = (
            self.loss_lambda_long_video * loss_long_video
            + self.loss_lambda_dynamics * loss_dynamics
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_progress * loss_progress
            + self.loss_lambda_terminal * loss_terminal
            + self.loss_lambda_rank * loss_rank
        )
        raw_losses = {
            "long_video": loss_long_video,
            "dynamics": loss_dynamics,
            "action": loss_action,
            "progress": loss_progress,
            "terminal": loss_terminal,
            "rank": loss_rank,
        }
        weights = {
            "long_video": self.loss_lambda_long_video,
            "dynamics": self.loss_lambda_dynamics,
            "action": self.loss_lambda_action,
            "progress": self.loss_lambda_progress,
            "terminal": self.loss_lambda_terminal,
            "rank": self.loss_lambda_rank,
        }
        metrics: dict[str, float] = {}
        for name, loss_value in raw_losses.items():
            raw = float(loss_value.detach().item())
            metrics[f"loss_{name}_raw"] = raw
            metrics[f"loss_{name}"] = float(weights[name] * raw)
        metrics["candidate_score_gap"] = float(
            (positive_score - negative_score).detach().mean().item()
        )
        metrics["negative_action_gap"] = float(negative_action_gap.item())
        metrics["candidate_future_latent_gap"] = float(
            candidate_future_latent_gap.item()
        )
        self._timing_end("training_loss_total", total_timing)
        if self.enable_timing_breakdown:
            metrics.update(self._get_timing_breakdown_metrics())
        return loss_total, metrics

    def _prepare_model4_context(
        self,
        *,
        prompt: Optional[str],
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt == use_context:
            raise ValueError("Provide exactly one of prompt or context/context_mask.")
        if use_prompt:
            prepared_context, prepared_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("Both context and context_mask are required.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError("Context must be [B, L, D] with mask [B, L].")
            prepared_context = context.to(device=self.device, dtype=self.torch_dtype)
            prepared_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if proprio is not None:
            prepared_context, prepared_mask = self._append_proprio_to_context(
                context=prepared_context,
                context_mask=prepared_mask,
                proprio=proprio,
            )
        return prepared_context, prepared_mask

    @torch.no_grad()
    def _rollout_and_score_candidates(
        self,
        *,
        observation_latents: torch.Tensor,
        candidate_actions: torch.Tensor,
        query_memory: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        num_video_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        rand_device: str,
        candidate_microbatch: int,
    ) -> dict[str, torch.Tensor]:
        if candidate_actions.ndim != 3:
            raise ValueError("candidate_actions must be [K,T,A]")
        candidate_count = int(candidate_actions.shape[0])
        if candidate_count <= 0 or candidate_microbatch <= 0:
            raise ValueError("candidate count and microbatch must be positive")
        observation_model, _ = self._maybe_downsample_video_latents_for_backbone(
            observation_latents
        )
        short_latent_frames = int(self.full_b2_config["short_latent_frames"])
        video_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(int(seed) + 104729)
        )
        shared_future_noise = torch.randn(
            (
                1,
                int(observation_model.shape[1]),
                short_latent_frames - 1,
                int(observation_model.shape[3]),
                int(observation_model.shape[4]),
            ),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        score_chunks = []
        progress_chunks = []
        terminal_chunks = []
        latent_chunks = []
        for start in range(0, candidate_count, candidate_microbatch):
            end = min(start + candidate_microbatch, candidate_count)
            chunk_size = end - start
            first = observation_model.expand(chunk_size, -1, -1, -1, -1)
            future = shared_future_noise.expand(chunk_size, -1, -1, -1, -1).clone()
            latents = torch.cat([first, future], dim=2)
            chunk_actions = candidate_actions[start:end]
            chunk_context = context.expand(chunk_size, -1, -1)
            chunk_context_mask = context_mask.expand(chunk_size, -1)
            timesteps, deltas = self.infer_video_scheduler.build_inference_schedule(
                num_inference_steps=num_video_inference_steps,
                device=self.device,
                dtype=latents.dtype,
                shift_override=sigma_shift,
            )
            for step_t, delta in zip(timesteps, deltas):
                timestep = step_t.expand(chunk_size)
                velocity = self._predict_video_only(
                    latents_video=latents,
                    timestep_video=timestep,
                    context=chunk_context,
                    context_mask=chunk_context_mask,
                    action=chunk_actions,
                    fuse_vae_embedding_in_latents=True,
                    apply_spatial_downsample=False,
                    restore_spatial_resolution=False,
                )
                latents = self.infer_video_scheduler.step(velocity, delta, latents)
                latents[:, :, 0:1] = first

            chunk_outcome = self.outcome_value_head(
                future_latents=latents[:, :, 1:],
                query_memory=query_memory[start:end],
            )
            score_chunks.append(chunk_outcome["score"])
            progress_chunks.append(chunk_outcome["progress_logit"])
            terminal_chunks.append(chunk_outcome["terminal_logit"])
            latent_chunks.append(latents)
        return {
            "score": torch.cat(score_chunks, dim=0),
            "progress_logit": torch.cat(progress_chunks, dim=0),
            "terminal_logit": torch.cat(terminal_chunks, dim=0),
            "predicted_latents": torch.cat(latent_chunks, dim=0),
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 10,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        candidate_count: Optional[int] = None,
        candidate_microbatch: Optional[int] = None,
        num_video_inference_steps: Optional[int] = None,
        return_predicted_latents: bool = False,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale
        self.eval()
        if int(action_horizon) != int(self.full_b2_config["candidate_action_horizon"]):
            raise ValueError(
                f"Model4 infer_action requires action_horizon="
                f"{self.full_b2_config['candidate_action_horizon']}."
            )
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError("Model4 infer_action expects one RGB image [1, 3, H, W].")
        if input_image.shape[-2] % 16 or input_image.shape[-1] % 16:
            raise ValueError("Input image height and width must be multiples of 16.")

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("proprio was provided but this model has no proprio encoder.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 2 or proprio.shape != (1, self.proprio_dim):
                raise ValueError(f"proprio must have shape [1, {self.proprio_dim}].")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
        elif self.proprio_dim is not None:
            raise ValueError("Model4 requires proprio at inference time.")

        prepared_context, prepared_mask = self._prepare_model4_context(
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
        )
        observation_latents = self._encode_input_image_latents_tensor(
            input_image=input_image.to(device=self.device, dtype=self.torch_dtype),
            tiled=tiled,
        )
        layer_states = self._build_action_layer_states(
            observation_latents=observation_latents,
            context=prepared_context,
            context_mask=prepared_mask,
            fuse_vae_embedding_in_latents=True,
        )
        base_query_memory, _ = self.action_policy.encode_queries(layer_states, proprio)

        resolved_candidate_count = int(
            self.full_b2_config["candidate_count"]
            if candidate_count is None
            else candidate_count
        )
        resolved_microbatch = int(
            self.full_b2_config["candidate_microbatch"]
            if candidate_microbatch is None
            else candidate_microbatch
        )
        resolved_video_steps = int(
            self.full_b2_config["video_inference_steps"]
            if num_video_inference_steps is None
            else num_video_inference_steps
        )
        if resolved_candidate_count <= 0 or resolved_microbatch <= 0:
            raise ValueError("candidate_count and candidate_microbatch must be positive")
        query_memory = base_query_memory.expand(resolved_candidate_count, -1, -1)
        action_generator = (
            None
            if seed is None
            else torch.Generator(device=rand_device).manual_seed(int(seed))
        )
        candidate_actions = self.action_policy.sample_from_queries(
            query_memory,
            action_horizon=action_horizon,
            scheduler=self.infer_action_scheduler,
            num_inference_steps=num_inference_steps,
            generator=action_generator,
            noise_device=rand_device,
            sigma_shift=sigma_shift,
        )
        outcome = self._rollout_and_score_candidates(
            observation_latents=observation_latents,
            candidate_actions=candidate_actions,
            query_memory=query_memory,
            context=prepared_context,
            context_mask=prepared_mask,
            num_video_inference_steps=resolved_video_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            candidate_microbatch=resolved_microbatch,
        )
        if not torch.isfinite(outcome["score"]).all():
            raise RuntimeError("Model4 candidate scorer produced a non-finite score.")
        selected_index = int(torch.argmax(outcome["score"]).item())
        result = {
            "action": candidate_actions[selected_index]
            .detach()
            .to(device="cpu", dtype=torch.float32),
            "candidate_scores": outcome["score"]
            .detach()
            .to(device="cpu", dtype=torch.float32),
            "candidate_progress": torch.sigmoid(outcome["progress_logit"])
            .detach()
            .to(device="cpu", dtype=torch.float32),
            "candidate_terminal_proximity": torch.sigmoid(outcome["terminal_logit"])
            .detach()
            .to(device="cpu", dtype=torch.float32),
            "selected_candidate": selected_index,
        }
        if return_predicted_latents:
            result["selected_video_latents"] = outcome["predicted_latents"][
                selected_index : selected_index + 1
            ].detach()
        return result

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 10,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = False,
        candidate_count: Optional[int] = None,
        candidate_microbatch: Optional[int] = None,
        num_video_inference_steps: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return the selected B2 action and its model-predicted short future."""

        del test_action_with_infer_action
        if action is not None:
            raise ValueError(
                "Model4 infer_joint does not accept expert actions; candidate actions are "
                "sampled by the online policy."
            )
        expected_video_frames = int(self.full_b2_config["short_video_frames"])
        if int(num_video_frames) != expected_video_frames:
            raise ValueError(
                f"Model4 B2 infer_joint predicts {expected_video_frames} video frames "
                f"for one 8-action decision, got {num_video_frames}."
            )
        result = self.infer_action(
            prompt=prompt,
            input_image=input_image,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            candidate_count=candidate_count,
            candidate_microbatch=candidate_microbatch,
            num_video_inference_steps=num_video_inference_steps,
            return_predicted_latents=True,
        )
        selected_latents = result.pop("selected_video_latents")
        if input_image.ndim == 3:
            image_height, image_width = input_image.shape[-2:]
        else:
            image_height, image_width = input_image.shape[-2:]
        full_latent_shape = (
            int(image_height) // int(self.vae.upsampling_factor),
            int(image_width) // int(self.vae.upsampling_factor),
        )
        selected_latents = self._restore_video_prediction_spatial_resolution(
            selected_latents,
            {"original_spatial_shape": full_latent_shape},
        )
        result["video"] = self._decode_latents(selected_latents, tiled=tiled)
        return result

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 10,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        del action_cfg_scale
        resolved_horizon = (
            int(self.full_b2_config["candidate_action_horizon"])
            if action_horizon is None
            else int(action_horizon)
        )
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=int(num_frames),
            action_horizon=resolved_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def log_parameter_summary(self):
        action_policy = self.action_policy
        self.state_fusion_action_expert = None
        try:
            super().log_parameter_summary()
        finally:
            self.state_fusion_action_expert = action_policy
        policy_total, policy_trainable = self._count_module_parameters(action_policy)
        outcome_total, outcome_trainable = self._count_module_parameters(
            self.outcome_value_head
        )
        action_embedding_total, action_embedding_trainable = self._count_module_parameters(
            getattr(self.video_expert, "action_embedding", None)
        )
        logger.info(
            "Model4 full B2: method=%s queries=%s query_dim=%s horizon=%s "
            "candidates=%s policy=%s/%s outcome=%s/%s action_embedding=%s/%s",
            self.method_id,
            action_policy.query_encoder.num_action_queries,
            action_policy.query_encoder.query_dim,
            action_policy.action_horizon,
            self.full_b2_config["candidate_count"],
            self._format_param_count(policy_trainable),
            self._format_param_count(policy_total),
            self._format_param_count(outcome_trainable),
            self._format_param_count(outcome_total),
            self._format_param_count(action_embedding_trainable),
            self._format_param_count(action_embedding_total),
        )

    @staticmethod
    def _sha256(path: str | Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            while True:
                chunk = handle.read(8 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def load_model3_warmstart(
        self,
        path: str | Path,
        *,
        expected_sha256: str | None,
    ) -> dict[str, Any]:
        """Load only model3-compatible states; model4-only modules stay initialized."""

        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Model3 warm-start checkpoint does not exist: {path}")
        actual_sha256 = self._sha256(path)
        if not expected_sha256:
            raise ValueError("Model3 warm start requires a pinned expected_sha256.")
        if actual_sha256.lower() != str(expected_sha256).lower():
            raise ValueError(
                f"Model3 warm-start SHA mismatch: expected {expected_sha256}, "
                f"got {actual_sha256}."
            )
        payload = torch.load(path, map_location="cpu")
        if payload.get("method_id") != self.model3_method_id:
            raise ValueError(
                f"Warm start must be {self.model3_method_id!r}, "
                f"got {payload.get('method_id')!r}."
            )
        if payload.get("model_class") != self.model3_class_name:
            raise ValueError(
                f"Warm start must be {self.model3_class_name!r}, "
                f"got {payload.get('model_class')!r}."
            )
        if int(payload.get("step", -1)) != 35000:
            raise ValueError(
                f"The initial Model4 warm start must be Model3 step 35000, "
                f"got {payload.get('step')!r}."
            )
        mot_state = payload.get("mot")
        if not isinstance(mot_state, dict):
            raise ValueError("Model3 warm start is missing `mot`.")
        incompatible = self.mot.load_state_dict(mot_state, strict=False)
        allowed_missing = {
            "mixtures.video.action_embedding.weight",
            "mixtures.video.action_embedding.bias",
        }
        missing = set(incompatible.missing_keys)
        unexpected = set(incompatible.unexpected_keys)
        if missing != allowed_missing or unexpected:
            raise ValueError(
                "Unexpected Model3->Model4 Wan incompatibility: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
            )
        policy_state = payload.get("action_policy_state_dict")
        if not isinstance(policy_state, dict):
            raise ValueError("Model3 warm start is missing `action_policy_state_dict`.")
        source_policy_config = payload.get("action_policy_config")
        if not isinstance(source_policy_config, dict):
            raise ValueError("Model3 warm start is missing `action_policy_config`.")
        target_policy_config = self.action_policy.config_dict()
        ignored_policy_fields = {"method_id", "use_gradient_checkpointing"}
        for config_key, target_value in target_policy_config.items():
            if config_key in ignored_policy_fields:
                continue
            if source_policy_config.get(config_key) != target_value:
                raise ValueError(
                    f"Model3 warm-start action policy mismatch for {config_key}: "
                    f"checkpoint={source_policy_config.get(config_key)!r}, "
                    f"model4={target_value!r}."
                )
        self.action_policy.load_state_dict(policy_state, strict=True)
        if self.proprio_encoder is not None:
            proprio_state = payload.get("proprio_encoder")
            if not isinstance(proprio_state, dict):
                raise ValueError("Model3 warm start is missing `proprio_encoder`.")
            self.proprio_encoder.load_state_dict(proprio_state, strict=True)
        self.model3_warmstart_identity = {
            "path": str(path),
            "sha256": actual_sha256,
            "step": payload.get("step"),
            "method_id": payload.get("method_id"),
            "model_class": payload.get("model_class"),
        }
        logger.info(
            "Loaded Model3 warm start: path=%s step=%s sha256=%s",
            path,
            payload.get("step"),
            actual_sha256,
        )
        return payload

    def _semantic_architecture_config(self) -> dict[str, Any]:
        video_expert = self.video_expert
        return {
            "video_backbone_type": str(self.video_backbone_type),
            "video_latent_spatial_downsample_factor": int(
                self.video_latent_spatial_downsample_factor
            ),
            "apply_video_latent_downsample_to_action_branch": bool(
                self.apply_video_latent_downsample_to_action_branch
            ),
            "video_attention_mask_mode": str(
                getattr(video_expert, "video_attention_mask_mode", "")
            ),
            "action_group_causal_mask_mode": str(
                getattr(video_expert, "action_group_causal_mask_mode", "")
            ),
            "action_conditioned": bool(
                getattr(video_expert, "action_conditioned", False)
            ),
            "adapter_layer_indices": list(
                getattr(video_expert, "adapter_layer_indices", ())
            ),
            "adapter_dim": int(getattr(video_expert, "adapter_dim", 0)),
            "adapter_scale": float(getattr(video_expert, "adapter_scale", 0.0)),
            "lora_layer_indices": list(
                getattr(video_expert, "lora_layer_indices", ())
            ),
            "lora_target_modules": list(
                getattr(video_expert, "lora_target_modules", ())
            ),
            "lora_rank": int(getattr(video_expert, "lora_rank", 0)),
            "lora_alpha": float(getattr(video_expert, "lora_alpha", 0.0)),
            "video_scheduler": {
                "train_shift": float(self.train_video_scheduler.shift),
                "infer_shift": float(self.infer_video_scheduler.shift),
                "num_train_timesteps": int(
                    self.train_video_scheduler.num_train_timesteps
                ),
            },
            "action_scheduler": {
                "train_shift": float(self.train_action_scheduler.shift),
                "infer_shift": float(self.infer_action_scheduler.shift),
                "num_train_timesteps": int(
                    self.train_action_scheduler.num_train_timesteps
                ),
            },
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        loss_config = {
            "lambda_long_video": self.loss_lambda_long_video,
            "lambda_dynamics": self.loss_lambda_dynamics,
            "lambda_action": self.loss_lambda_action,
            "lambda_progress": self.loss_lambda_progress,
            "lambda_terminal": self.loss_lambda_terminal,
            "lambda_rank": self.loss_lambda_rank,
            "rank_margin": self.rank_margin,
            "terminal_positive_weight": self.terminal_positive_weight,
        }
        payload = {
            "method_id": self.method_id,
            "model_class": type(self).__name__,
            "architecture_version": self.architecture_version,
            "mot": self.mot.state_dict(),
            "action_policy_state_dict": self.action_policy.state_dict(),
            "action_policy_config": self.action_policy.config_dict(),
            "outcome_value_head_state_dict": self.outcome_value_head.state_dict(),
            "outcome_value_head_config": self.outcome_value_head.config_dict(),
            "full_b2_config": dict(self.full_b2_config),
            "semantic_architecture_config": self._semantic_architecture_config(),
            "model3_warmstart_identity": self.model3_warmstart_identity,
            "loss_config": loss_config,
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    @staticmethod
    def _semantic_full_b2_checkpoint_config(config: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in config.items()
            if not key.endswith("_gradient_checkpointing")
        }

    @staticmethod
    def _semantic_action_policy_checkpoint_config(
        config: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            key: value
            for key, value in config.items()
            if key != "use_gradient_checkpointing"
        }

    def load_checkpoint(self, path, optimizer=None):
        """Strict Model4 resume loader; Model3 checkpoints are deliberately rejected."""

        payload = torch.load(path, map_location="cpu")
        if payload.get("method_id") != self.method_id:
            raise ValueError(
                f"Model4 checkpoint method_id must be {self.method_id!r}, "
                f"got {payload.get('method_id')!r} from {path}."
            )
        if payload.get("model_class") != type(self).__name__:
            raise ValueError(
                f"Model4 checkpoint model_class must be {type(self).__name__!r}, "
                f"got {payload.get('model_class')!r}."
            )
        if payload.get("architecture_version") != self.architecture_version:
            raise ValueError("Model4 checkpoint architecture_version mismatch.")
        checkpoint_full_b2 = payload.get("full_b2_config")
        if not isinstance(checkpoint_full_b2, dict) or (
            self._semantic_full_b2_checkpoint_config(checkpoint_full_b2)
            != self._semantic_full_b2_checkpoint_config(self.full_b2_config)
        ):
            raise ValueError("Model4 checkpoint full_b2_config mismatch.")
        if payload.get("semantic_architecture_config") != self._semantic_architecture_config():
            raise ValueError("Model4 checkpoint semantic architecture config mismatch.")
        checkpoint_policy = payload.get("action_policy_config")
        if not isinstance(checkpoint_policy, dict) or (
            self._semantic_action_policy_checkpoint_config(checkpoint_policy)
            != self._semantic_action_policy_checkpoint_config(
                self.action_policy.config_dict()
            )
        ):
            raise ValueError("Model4 checkpoint action_policy_config mismatch.")
        if payload.get("outcome_value_head_config") != self.outcome_value_head.config_dict():
            raise ValueError("Model4 checkpoint outcome_value_head_config mismatch.")
        expected_loss_config = {
            "lambda_long_video": self.loss_lambda_long_video,
            "lambda_dynamics": self.loss_lambda_dynamics,
            "lambda_action": self.loss_lambda_action,
            "lambda_progress": self.loss_lambda_progress,
            "lambda_terminal": self.loss_lambda_terminal,
            "lambda_rank": self.loss_lambda_rank,
            "rank_margin": self.rank_margin,
            "terminal_positive_weight": self.terminal_positive_weight,
        }
        if payload.get("loss_config") != expected_loss_config:
            raise ValueError("Model4 checkpoint loss_config mismatch.")
        checkpoint_warmstart = payload.get("model3_warmstart_identity")
        if not isinstance(checkpoint_warmstart, dict):
            raise ValueError("Model4 checkpoint is missing model3_warmstart_identity.")
        current_warmstart = self.model3_warmstart_identity
        if isinstance(current_warmstart, dict):
            for identity_key in ("sha256", "step", "method_id", "model_class"):
                if checkpoint_warmstart.get(identity_key) != current_warmstart.get(identity_key):
                    raise ValueError(
                        f"Model4 checkpoint warm-start identity mismatch for {identity_key}."
                    )

        mot_state = payload.get("mot")
        policy_state = payload.get("action_policy_state_dict")
        outcome_state = payload.get("outcome_value_head_state_dict")
        if not isinstance(mot_state, dict):
            raise ValueError(f"Model4 checkpoint is missing a valid `mot` state: {path}")
        if not isinstance(policy_state, dict):
            raise ValueError(f"Model4 checkpoint is missing action policy state: {path}")
        if not isinstance(outcome_state, dict):
            raise ValueError(f"Model4 checkpoint is missing outcome head state: {path}")
        self.mot.load_state_dict(mot_state, strict=True)
        self.action_policy.load_state_dict(policy_state, strict=True)
        self.outcome_value_head.load_state_dict(outcome_state, strict=True)
        self.model3_warmstart_identity = checkpoint_warmstart

        if self.proprio_encoder is not None:
            proprio_state = payload.get("proprio_encoder")
            if not isinstance(proprio_state, dict):
                raise ValueError(f"Model4 checkpoint is missing `proprio_encoder`: {path}")
            self.proprio_encoder.load_state_dict(proprio_state, strict=True)
        if optimizer is not None:
            optimizer_state = payload.get("optimizer")
            if not isinstance(optimizer_state, dict):
                raise ValueError("Requested optimizer resume but checkpoint has no optimizer.")
            optimizer.load_state_dict(optimizer_state)
        return payload
