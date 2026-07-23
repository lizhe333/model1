from __future__ import annotations

import pytest
import torch
import inspect

from model4.models import OutcomeValueHead


def _make_head() -> OutcomeValueHead:
    return OutcomeValueHead(
        latent_channels=4,
        query_dim=8,
        hidden_dim=16,
        num_heads=2,
        num_layers=2,
        num_outcome_queries=3,
        ffn_multiplier=2,
        spatial_patch_size=2,
        terminal_score_weight=0.25,
    )


def _make_inputs(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        "future_latents": torch.randn(batch_size, 4, 2, 4, 6),
        "query_memory": torch.randn(batch_size, 5, 8),
    }


def test_outcome_head_returns_progress_terminal_proxy_and_candidate_score() -> None:
    torch.manual_seed(10)
    head = _make_head()
    outputs = head(**_make_inputs())

    assert set(outputs) == {"progress_logit", "terminal_logit", "score"}
    assert all(value.shape == (2,) for value in outputs.values())
    assert all(torch.isfinite(value).all() for value in outputs.values())
    assert torch.allclose(
        outputs["score"],
        outputs["progress_logit"] + 0.25 * outputs["terminal_logit"],
    )


def test_candidate_score_depends_on_predicted_future_latent() -> None:
    torch.manual_seed(11)
    head = _make_head().eval()
    inputs = _make_inputs(batch_size=1)
    baseline = head(**inputs)["score"]

    changed_latents = inputs["future_latents"].clone()
    changed_latents[:, 0, 1, 1, 2] += 5.0
    changed = head(**{**inputs, "future_latents": changed_latents})["score"]

    assert not torch.allclose(baseline, changed, rtol=1.0e-6, atol=1.0e-7)


def test_outcome_loss_backpropagates_through_rollout_and_scorer_inputs() -> None:
    torch.manual_seed(12)
    head = _make_head()
    inputs = _make_inputs()
    for tensor in inputs.values():
        tensor.requires_grad_(True)

    outputs = head(**inputs)
    loss = (
        outputs["progress_logit"].square().mean()
        + outputs["terminal_logit"].square().mean()
        + outputs["score"].mean()
    )
    loss.backward()

    for name, tensor in inputs.items():
        assert tensor.grad is not None, name
        assert torch.isfinite(tensor.grad).all(), name
        assert tensor.grad.abs().sum() > 0, name
    assert head.latent_encoder.weight.grad is not None
    assert head.query_projection.weight.grad is not None


def test_outcome_head_has_no_raw_candidate_action_input() -> None:
    signature = inspect.signature(OutcomeValueHead.forward)
    assert "candidate_actions" not in signature.parameters


def test_outcome_head_rejects_wrong_query_width() -> None:
    head = _make_head()
    inputs = _make_inputs()
    inputs["query_memory"] = torch.randn(2, 5, 7)

    with pytest.raises(ValueError, match="query_memory width"):
        head(**inputs)


def test_outcome_head_distinguishes_future_temporal_order() -> None:
    torch.manual_seed(13)
    head = _make_head().eval()
    inputs = _make_inputs(batch_size=1)
    forward_score = head(**inputs)["score"]
    reversed_score = head(
        future_latents=inputs["future_latents"].flip(dims=(2,)),
        query_memory=inputs["query_memory"],
    )["score"]

    assert not torch.allclose(forward_score, reversed_score, rtol=1.0e-6, atol=1.0e-7)
