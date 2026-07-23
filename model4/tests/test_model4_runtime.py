import pytest

from model4 import runtime
from model4.models import Model4WAM


def _factory_kwargs():
    return {
        "model_id": "test-model",
        "tokenizer_model_id": "test-tokenizer",
        "video_dit_config": {"text_dim": 16, "action_conditioned": True},
        "action_dit_config": {"action_dim": 3},
        "video_scheduler": {},
        "action_scheduler": {
            "train_shift": 5.0,
            "infer_shift": 5.0,
            "num_train_timesteps": 1000,
        },
        "wam_adapter": {
            "use_wam_adapter": True,
            "remove_original_action_expert": True,
        },
        "action_query_policy_config": {
            "num_action_queries": 64,
            "action_horizon": 8,
        },
        "full_b2_config": {
            "enabled": True,
            "action_video_freq_ratio": 1,
            "environment_video_frames": 33,
            "long_latent_frames": 9,
            "short_latent_frames": 3,
            "short_video_frames": 9,
            "long_action_horizon": 32,
            "candidate_action_horizon": 8,
            "actions_per_latent_transition": 4,
            "candidate_count": 4,
            "candidate_microbatch": 1,
            "action_inference_steps": 10,
            "video_inference_steps": 10,
        },
        "outcome_value_head_config": {"hidden_dim": 16},
        "model3_warmstart_path": "/tmp/model3-step35000.pt",
        "model3_warmstart_sha256": "a" * 64,
    }


def test_model4_factory_passes_public_query_config_to_model4(monkeypatch):
    captured = {}

    def fake_from_pretrained(cls, **kwargs):
        captured.update(kwargs)
        return "model4"

    monkeypatch.setattr(Model4WAM, "from_wan22_pretrained", classmethod(fake_from_pretrained))
    result = runtime.create_model4_wam(**_factory_kwargs())

    assert result == "model4"
    policy_config = captured["action_query_policy_config"]
    assert policy_config["num_action_queries"] == 64
    assert policy_config["action_horizon"] == 8
    assert captured["full_b2_config"]["candidate_count"] == 4
    assert captured["outcome_value_head_config"]["hidden_dim"] == 16
    assert captured["model3_warmstart_sha256"] == "a" * 64


def test_model4_factory_rejects_state_fusion_config():
    kwargs = _factory_kwargs()
    kwargs["state_fusion_action_expert_config"] = {"decoder_type": "dit_flow"}
    with pytest.raises(ValueError, match="cannot consume a StateFusion"):
        runtime.create_model4_wam(**kwargs)


def test_model4_factory_rejects_observation_only_video_dit():
    kwargs = _factory_kwargs()
    kwargs["video_dit_config"]["action_conditioned"] = False
    with pytest.raises(ValueError, match="action_conditioned=true"):
        runtime.create_model4_wam(**kwargs)
