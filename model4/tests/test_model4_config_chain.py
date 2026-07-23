from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from model4.config import load_config
from model4.contracts import ContractError, validate_contract
from model4.launch import _run_and_tee, build_backend_command, build_backend_environment


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "model4/configs/libero_spatial.json"


def test_full_b2_typed_contract_without_asset_probe() -> None:
    config = load_config(CONFIG)
    result = validate_contract(config, check_paths=False)

    assert result["passed"]
    assert config.architecture.parent_track == "model3"
    assert config.architecture.action_conditioned_video_dit
    assert config.architecture.full_video_dit_candidate_rollout
    assert config.architecture.long_latent_frames == 9
    assert config.architecture.short_latent_frames == 3
    assert config.data.action_video_freq_ratio == 1
    assert config.architecture.candidate_count == 4
    assert config.training.batch_size == 8
    assert config.training.gradient_accumulation_steps == 2
    assert not config.training.gradient_checkpointing.long_video
    assert config.training.gradient_checkpointing.short_dynamics
    assert not config.training.gradient_checkpointing.observation
    assert not config.training.gradient_checkpointing.action_dit
    assert config.data.pretrained_norm_stats.name == "dataset_stats.json"
    assert len(config.data.pretrained_norm_stats_sha256) == 64


def test_ratio_four_cannot_launch_as_model4_full_b2() -> None:
    config = load_config(CONFIG)
    invalid = replace(
        config,
        data=replace(config.data, action_video_freq_ratio=4),
    )
    with pytest.raises(ContractError, match="frequency ratio 1"):
        validate_contract(invalid, check_paths=False)


def test_launcher_exports_full_b2_and_warmstart_contract() -> None:
    config = load_config(CONFIG)
    output = config.backend_runs_root / "unit-test"
    environment = build_backend_environment(config, output, "unit-test")
    command = build_backend_command(config)

    assert command[-2:] == [
        "model=model4_full_b2",
        "train_visualization.enabled=false",
    ]
    assert environment["GPU_IDS"] == "0,1,2,3"
    assert environment["ACTION_VIDEO_FREQ_RATIO"] == "1"
    assert environment["MODEL3_WARMSTART_PATH"] == str(
        config.initialization.model3_checkpoint
    )
    assert environment["MODEL3_WARMSTART_SHA256"] == (
        config.initialization.model3_checkpoint_sha256
    )
    assert environment["CANDIDATE_COUNT"] == "4"
    assert environment["VIDEO_INFERENCE_STEPS"] == "10"
    assert environment["BATCH_SIZE"] == "8"
    assert environment["GRAD_ACC"] == "2"
    assert environment["USE_GRADIENT_CHECKPOINTING"] == "false"
    assert environment["LONG_VIDEO_GRADIENT_CHECKPOINTING"] == "false"
    assert environment["SHORT_DYNAMICS_GRADIENT_CHECKPOINTING"] == "true"
    assert environment["OBSERVATION_GRADIENT_CHECKPOINTING"] == "false"
    assert environment["ACTION_DIT_GRADIENT_CHECKPOINTING"] == "false"
    assert environment["EVAL_EVERY"] == "0"
    assert environment["LOG_EVERY"] == "1"
    assert environment["PRETRAINED_NORM_STATS_PATH"] == str(
        config.data.pretrained_norm_stats
    )
    assert environment["PRETRAINED_NORM_STATS_SHA256"] == (
        config.data.pretrained_norm_stats_sha256
    )
    assert environment["FASTWAM_STRICT_DATASET_ERRORS"] == "true"


def test_hydra_composes_the_full_b2_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(CONFIG)
    monkeypatch.setenv("MODEL3_WARMSTART_PATH", str(config.initialization.model3_checkpoint))
    monkeypatch.setenv(
        "MODEL3_WARMSTART_SHA256",
        config.initialization.model3_checkpoint_sha256,
    )
    backend_config_dir = ROOT / "model4/third_party/light_wam/configs"
    model4_config_dir = ROOT / "model4/configs/hydra"
    with initialize_config_dir(
        version_base=None,
        config_dir=str(backend_config_dir.resolve()),
    ):
        cfg = compose(
            config_name="train",
            overrides=[
                f"hydra.searchpath=[file://{model4_config_dir.resolve()}]",
                "model=model4_full_b2",
                "task=libero_uncond_2cam224_1e-4",
                "data.train.action_video_freq_ratio=1",
            ],
        )

    assert cfg.model._target_ == "model4.runtime.create_model4_wam"
    assert cfg.model.state_fusion_action_expert_config is None
    assert cfg.model.video_dit_config.action_conditioned is True
    assert cfg.model.video_dit_config.use_gradient_checkpointing is False
    assert cfg.model.full_b2_config.long_video_gradient_checkpointing is False
    assert cfg.model.full_b2_config.short_dynamics_gradient_checkpointing is True
    assert cfg.model.full_b2_config.observation_gradient_checkpointing is False
    assert cfg.model.action_query_policy_config.use_gradient_checkpointing is False
    assert cfg.model.full_b2_config.action_video_freq_ratio == 1
    assert cfg.model.full_b2_config.long_latent_frames == 9
    assert cfg.model.full_b2_config.short_latent_frames == 3
    assert cfg.model.full_b2_config.candidate_count == 4
    assert cfg.model.outcome_value_head_config.latent_channels == 16
    assert cfg.model.loss.lambda_dynamics == 1.0
    assert cfg.model.model3_warmstart_path == str(
        config.initialization.model3_checkpoint
    )


def test_launcher_tees_backend_output_to_persistent_log(tmp_path, capsys) -> None:
    log_path = tmp_path / "logs" / "formal_training.log"
    return_code = _run_and_tee(
        [sys.executable, "-c", "print('model4 finite loss evidence')"],
        cwd=ROOT,
        env=os.environ.copy(),
        log_path=log_path,
    )

    assert return_code == 0
    assert "model4 finite loss evidence" in capsys.readouterr().out
    assert log_path.read_text(encoding="utf-8") == "model4 finite loss evidence\n"
