from __future__ import annotations

from types import SimpleNamespace

import torch

from model4.models import (
    Model4VLAQueryDiTActionExpert,
    Model4WAM,
    OutcomeValueHead,
)
from model4.third_party.light_wam.src.lightwam.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


def _tiny_policy() -> Model4VLAQueryDiTActionExpert:
    return Model4VLAQueryDiTActionExpert(
        video_hidden_dim=8,
        action_dim=3,
        num_fusion_layers=3,
        proprio_dim=2,
        query_dim=16,
        num_action_queries=5,
        query_num_heads=2,
        query_bridge_depth=1,
        hidden_dim=16,
        ffn_dim=32,
        num_heads=2,
        attn_head_dim=8,
        num_layers=2,
        freq_dim=8,
        action_horizon=8,
    )


def _tiny_model() -> Model4WAM:
    model = Model4WAM.__new__(Model4WAM)
    torch.nn.Module.__init__(model)
    model.state_fusion_action_expert = _tiny_policy()
    model.outcome_value_head = OutcomeValueHead(
        latent_channels=1,
        query_dim=16,
        hidden_dim=16,
        num_heads=2,
        num_layers=1,
        num_outcome_queries=2,
        ffn_multiplier=2,
        spatial_patch_size=1,
    )
    model.device = torch.device("cpu")
    model.torch_dtype = torch.float32
    model.video_backbone_type = "tiny_wan"
    model.video_latent_spatial_downsample_factor = 1
    model.apply_video_latent_downsample_to_action_branch = False
    model.video_expert = SimpleNamespace(
        video_attention_mask_mode="first_frame_causal",
        action_group_causal_mask_mode="group_diagonal",
        action_conditioned=True,
        adapter_layer_indices=(0,),
        adapter_dim=4,
        adapter_scale=1.0,
        lora_layer_indices=(0,),
        lora_target_modules=("ffn.0",),
        lora_rank=2,
        lora_alpha=4.0,
    )
    model.full_b2_config = Model4WAM._normalize_full_b2_config(
        {
            "action_video_freq_ratio": 1,
            "environment_video_frames": 33,
            "long_latent_frames": 9,
            "long_action_horizon": 32,
            "short_video_frames": 9,
            "short_latent_frames": 3,
            "candidate_action_horizon": 8,
            "candidate_count": 4,
            "candidate_microbatch": 1,
            "video_inference_steps": 2,
        }
    )
    model.loss_lambda_long_video = 1.0
    model.loss_lambda_dynamics = 1.0
    model.loss_lambda_action = 1.0
    model.loss_lambda_progress = 0.25
    model.loss_lambda_terminal = 0.1
    model.loss_lambda_rank = 0.1
    model.rank_margin = 0.2
    model.terminal_positive_weight = 2.0
    model.action_temporal_weighting_enabled = False
    model.action_temporal_weighting_num_prefix_steps = None
    model.action_temporal_weighting_prefix_weight = 1.0
    model.action_temporal_weighting_tail_weight = 1.0
    model.enable_timing_breakdown = False
    model.timing_breakdown_sync_cuda = False
    model._timing_breakdown = {}
    model.vae = SimpleNamespace(temporal_downsample_factor=4)
    model.train_video_scheduler = WanContinuousFlowMatchScheduler()
    model.infer_video_scheduler = WanContinuousFlowMatchScheduler()
    model.train_action_scheduler = WanContinuousFlowMatchScheduler()
    model.infer_action_scheduler = WanContinuousFlowMatchScheduler()
    return model


def test_full_b2_training_loss_has_all_losses_and_gradient_paths() -> None:
    torch.manual_seed(7)
    model = _tiny_model()
    batch_size = 2
    inputs = {
        "input_latents": torch.randn(batch_size, 1, 9, 2, 2),
        "first_frame_latents": torch.randn(batch_size, 1, 1, 2, 2),
        "context": torch.randn(batch_size, 4, 6),
        "context_mask": torch.ones(batch_size, 4, dtype=torch.bool),
        "action": torch.randn(batch_size, 32, 3),
        "action_is_pad": torch.zeros(batch_size, 32, dtype=torch.bool),
        "image_is_pad": torch.zeros(batch_size, 33, dtype=torch.bool),
        "fuse_vae_embedding_in_latents": True,
        "proprio": torch.randn(batch_size, 2),
        "demo_progress_target": torch.tensor([0.25, 0.75]),
        "terminal_within_horizon": torch.tensor([0.0, 1.0]),
    }
    model.build_inputs = lambda sample, tiled=False: inputs
    model._build_video_training_supervision_latents = lambda latents: latents
    model._prepare_video_training_targets = lambda **kwargs: {
        "latents_video": kwargs["video_supervision_latents"],
        "target_video": torch.zeros_like(kwargs["video_supervision_latents"]),
        "apply_spatial_downsample": False,
        "restore_spatial_resolution": False,
    }
    model.video_scale = torch.nn.Parameter(torch.tensor(0.5))
    model.full_b2_config["long_video_gradient_checkpointing"] = False
    model.full_b2_config["short_dynamics_gradient_checkpointing"] = True
    video_checkpoint_calls: list[bool] = []

    def predict_video(**kwargs):
        video_checkpoint_calls.append(bool(kwargs["use_gradient_checkpointing"]))
        action_signal = kwargs["action"].mean(dim=(1, 2)).view(-1, 1, 1, 1, 1)
        return kwargs["latents_video"] * model.video_scale + action_signal

    model._predict_video_only = predict_video
    model.layer_memory = torch.nn.Parameter(torch.randn(1, 4, 8))

    def build_layer_states(**kwargs):
        batch = int(kwargs["observation_latents"].shape[0])
        memory = model.layer_memory.expand(batch, -1, -1)
        return [
            {"layer_idx": layer_idx, "adapted": memory}
            for layer_idx in (8, 16, 24)
        ]

    model._build_action_layer_states = build_layer_states

    loss, metrics = model.training_loss(sample={})
    loss.backward()

    assert torch.isfinite(loss)
    expected_losses = {"long_video", "dynamics", "action", "progress", "terminal", "rank"}
    assert expected_losses == {
        key.removeprefix("loss_").removesuffix("_raw")
        for key in metrics
        if key.startswith("loss_") and key.endswith("_raw")
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["negative_action_gap"] > 0.0
    assert metrics["candidate_future_latent_gap"] > 0.0
    assert model.video_scale.grad is not None and model.video_scale.grad.abs() > 0
    assert model.layer_memory.grad is not None and model.layer_memory.grad.norm() > 0
    assert model.action_policy.action_encoder.weight.grad is not None
    assert model.action_policy.query_encoder.action_queries.grad is not None
    assert model.outcome_value_head.progress_head.weight.grad is not None
    assert model.outcome_value_head.terminal_head.weight.grad is not None
    assert video_checkpoint_calls == [False, True]


def test_observation_checkpoint_policy_reaches_wan_forward() -> None:
    model = _tiny_model()
    model.full_b2_config["observation_gradient_checkpointing"] = False
    checkpoint_calls: list[bool] = []

    class FakeVideoExpert:
        def forward_backbone(self, pre_state, *, use_gradient_checkpointing):
            checkpoint_calls.append(bool(use_gradient_checkpointing))
            return pre_state["tokens"]

    model.video_expert = FakeVideoExpert()
    model._build_action_observation_video_pre = lambda **kwargs: {
        "tokens": torch.zeros(1, 1, 1)
    }
    model._build_multilayer_action_fusion_inputs = lambda: []

    states = model._build_action_layer_states(
        observation_latents=torch.zeros(1, 1, 1, 2, 2),
        context=torch.zeros(1, 1, 1),
        context_mask=torch.ones(1, 1, dtype=torch.bool),
        fuse_vae_embedding_in_latents=True,
    )

    assert states == []
    assert checkpoint_calls == [False]


def test_infer_action_returns_the_candidate_selected_by_outcome_score() -> None:
    torch.manual_seed(9)
    model = _tiny_model()
    model.proprio_dim = 2
    candidates = torch.stack(
        [torch.full((8, 3), float(candidate_idx)) for candidate_idx in range(4)]
    )
    model._prepare_model4_context = lambda **kwargs: (
        torch.zeros(1, 4, 6),
        torch.ones(1, 4, dtype=torch.bool),
    )
    model._encode_input_image_latents_tensor = lambda **kwargs: torch.zeros(1, 1, 1, 2, 2)
    layer_states = [
        {"layer_idx": layer_idx, "adapted": torch.zeros(1, 4, 8)}
        for layer_idx in (8, 16, 24)
    ]
    model._build_action_layer_states = lambda **kwargs: layer_states
    model.action_policy.sample_from_queries = lambda *args, **kwargs: candidates
    model._rollout_and_score_candidates = lambda **kwargs: {
        "score": torch.tensor([0.1, -1.0, 3.0, 0.2]),
        "progress_logit": torch.zeros(4),
        "terminal_logit": torch.zeros(4),
    }

    result = model.infer_action(
        prompt=None,
        input_image=torch.zeros(1, 3, 16, 16),
        action_horizon=8,
        proprio=torch.zeros(1, 2),
        context=torch.zeros(1, 4, 6),
        context_mask=torch.ones(1, 4, dtype=torch.bool),
        candidate_count=4,
        num_inference_steps=2,
        num_video_inference_steps=2,
    )

    assert result["selected_candidate"] == 2
    assert torch.equal(result["action"], candidates[2])


def test_model4_checkpoint_round_trip_is_strict(tmp_path) -> None:
    model = _tiny_model()
    model.mot = torch.nn.Linear(3, 3)
    model.proprio_encoder = torch.nn.Linear(2, 6)
    model.model3_warmstart_identity = {
        "step": 35000,
        "sha256": "a" * 64,
    }
    model.loss_lambda_long_video = 1.0
    checkpoint = tmp_path / "model4.pt"
    expected_mot = {key: value.detach().clone() for key, value in model.mot.state_dict().items()}
    expected_outcome = {
        key: value.detach().clone()
        for key, value in model.outcome_value_head.state_dict().items()
    }

    model.save_checkpoint(checkpoint, step=4)
    with torch.no_grad():
        for parameter in model.mot.parameters():
            parameter.zero_()
        for parameter in model.outcome_value_head.parameters():
            parameter.zero_()
    payload = model.load_checkpoint(checkpoint)

    assert payload["architecture_version"] == Model4WAM.architecture_version
    assert payload["step"] == 4
    for key, value in expected_mot.items():
        assert torch.equal(model.mot.state_dict()[key], value)
    for key, value in expected_outcome.items():
        assert torch.equal(model.outcome_value_head.state_dict()[key], value)

    payload["method_id"] = Model4WAM.model3_method_id
    bad_checkpoint = tmp_path / "model3-as-resume.pt"
    torch.save(payload, bad_checkpoint)
    try:
        model.load_checkpoint(bad_checkpoint)
    except ValueError as error:
        assert "method_id" in str(error)
    else:
        raise AssertionError("A model3 identity must not pass the strict model4 resume loader")


def test_checkpoint_resume_ignores_gradient_recomputation_policy(tmp_path) -> None:
    model = _tiny_model()
    model.mot = torch.nn.Linear(3, 3)
    model.proprio_encoder = None
    model.model3_warmstart_identity = {
        "step": 35000,
        "sha256": "a" * 64,
        "method_id": Model4WAM.model3_method_id,
        "model_class": Model4WAM.model3_class_name,
    }
    checkpoint = tmp_path / "model4-runtime-policy.pt"
    model.save_checkpoint(checkpoint, step=8)

    model.full_b2_config["long_video_gradient_checkpointing"] = False
    model.full_b2_config["short_dynamics_gradient_checkpointing"] = False
    model.full_b2_config["observation_gradient_checkpointing"] = False
    model.action_policy.use_gradient_checkpointing = True

    payload = model.load_checkpoint(checkpoint)
    assert payload["step"] == 8
