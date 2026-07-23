from __future__ import annotations

import torch

from model4.third_party.light_wam.src.lightwam.models.wan22 import wan_video_dit
from model4.third_party.light_wam.src.lightwam.models.wan22.wan_video_dit import (
    WanVideoDiT,
    sinusoidal_embedding_1d,
)


def _tiny_action_conditioned_wan() -> WanVideoDiT:
    return WanVideoDiT(
        hidden_dim=12,
        in_dim=2,
        ffn_dim=24,
        out_dim=2,
        text_dim=4,
        freq_dim=8,
        eps=1.0e-6,
        patch_size=(1, 1, 1),
        num_heads=2,
        attn_head_dim=6,
        num_layers=1,
        has_image_input=False,
        seperated_timestep=True,
        require_vae_embedding=False,
        require_clip_embedding=False,
        fuse_vae_embedding_in_latents=True,
        action_conditioned=True,
        action_dim=3,
        action_group_causal_mask_mode="group_diagonal",
        video_attention_mask_mode="first_frame_causal",
    )


def test_action_position_embedding_is_float_and_non_degenerate() -> None:
    positions = torch.arange(8, dtype=torch.float32)
    embedding = sinusoidal_embedding_1d(12, positions)

    assert embedding.dtype == torch.float32
    assert torch.unique(embedding, dim=0).shape[0] == 8
    assert embedding[1:].abs().sum() > 0


def test_wan_future_changes_when_actions_are_permuted_inside_one_group() -> None:
    torch.manual_seed(31)
    model = _tiny_action_conditioned_wan().eval()
    latents = torch.randn(1, 2, 3, 2, 2)
    timestep = torch.tensor([500.0])
    context = torch.randn(1, 3, 4)
    context_mask = torch.ones(1, 3, dtype=torch.bool)
    actions = torch.randn(1, 8, 3)
    permuted = actions.clone()
    permuted[:, 0] = actions[:, 1]
    permuted[:, 1] = actions[:, 0]

    with torch.no_grad():
        baseline = model(
            latents,
            timestep,
            context,
            context_mask=context_mask,
            action=actions,
            fuse_vae_embedding_in_latents=True,
        )
        changed = model(
            latents,
            timestep,
            context,
            context_mask=context_mask,
            action=permuted,
            fuse_vae_embedding_in_latents=True,
        )

    assert not torch.equal(baseline, changed)
    assert (baseline - changed).abs().max() > 1.0e-7


def test_action_conditioned_future_loss_trains_wan_action_embedding() -> None:
    torch.manual_seed(32)
    model = _tiny_action_conditioned_wan().train()
    output = model(
        torch.randn(1, 2, 3, 2, 2),
        torch.tensor([500.0]),
        torch.randn(1, 3, 4),
        context_mask=torch.ones(1, 3, dtype=torch.bool),
        action=torch.randn(1, 8, 3),
        fuse_vae_embedding_in_latents=True,
    )
    output.square().mean().backward()

    gradient = model.action_embedding.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_wan_checkpointing_can_be_selected_per_forward(monkeypatch) -> None:
    torch.manual_seed(33)
    model = _tiny_action_conditioned_wan().train()
    model.use_gradient_checkpointing = False
    pre_state = model.pre_dit(
        x=torch.randn(1, 2, 3, 2, 2),
        timestep=torch.tensor([500.0]),
        context=torch.randn(1, 3, 4),
        context_mask=torch.ones(1, 3, dtype=torch.bool),
        action=torch.randn(1, 8, 3),
        fuse_vae_embedding_in_latents=True,
    )
    checkpoint_calls: list[bool] = []

    def record_checkpoint(module, enabled, *args, **kwargs):
        checkpoint_calls.append(bool(enabled))
        return module(*args, **kwargs)

    monkeypatch.setattr(
        wan_video_dit,
        "gradient_checkpoint_forward",
        record_checkpoint,
    )

    model.forward_backbone(pre_state, use_gradient_checkpointing=True)
    assert checkpoint_calls == [True]

    checkpoint_calls.clear()
    model.forward_backbone(pre_state, use_gradient_checkpointing=False)
    assert checkpoint_calls == []
