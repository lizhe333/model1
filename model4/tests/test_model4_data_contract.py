from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest
import torch

from model4.third_party.light_wam.src.lightwam.datasets.lerobot.processors.lightwam_processor import (
    preserve_demo_outcome_targets,
)
from model4.third_party.light_wam.src.lightwam.datasets.lerobot.robot_video_dataset import (
    RobotVideoDataset,
    compute_demo_outcome_targets,
)
from model4.third_party.light_wam.src.lightwam.utils.latent_cache_meta import (
    build_canonical_video_latent_meta_payload,
    build_video_latent_shape_contract,
    validate_video_latent_cache_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRECOMPUTE_SCRIPT = (
    PROJECT_ROOT / "model4" / "third_party" / "light_wam" / "scripts" / "precompute.sh"
)


def test_demo_outcome_targets_follow_episode_bounds() -> None:
    starts = torch.tensor([0, 10], dtype=torch.int64)
    ends = torch.tensor([10, 20], dtype=torch.int64)

    start = compute_demo_outcome_targets(
        sample_idx=0,
        episode_starts=starts,
        episode_ends=ends,
        outcome_horizon=8,
    )
    assert start["demo_progress_target"].item() == pytest.approx(8.0 / 9.0)
    assert start["terminal_within_horizon"].item() == 0.0

    reaches_end = compute_demo_outcome_targets(
        sample_idx=1,
        episode_starts=starts,
        episode_ends=ends,
        outcome_horizon=8,
    )
    assert reaches_end["demo_progress_target"].item() == 1.0
    assert reaches_end["terminal_within_horizon"].item() == 1.0

    next_episode = compute_demo_outcome_targets(
        sample_idx=10,
        episode_starts=starts,
        episode_ends=ends,
        outcome_horizon=8,
    )
    assert next_episode["demo_progress_target"].item() == pytest.approx(8.0 / 9.0)
    assert next_episode["terminal_within_horizon"].item() == 0.0


def test_processor_preserves_scalar_demo_targets() -> None:
    source = {
        "demo_progress_target": torch.tensor(0.75),
        "terminal_within_horizon": 1.0,
    }
    destination: dict[str, torch.Tensor] = {}
    preserve_demo_outcome_targets(source, destination)

    assert destination["demo_progress_target"].shape == torch.Size([])
    assert destination["demo_progress_target"].dtype == torch.float32
    assert destination["demo_progress_target"].item() == pytest.approx(0.75)
    assert destination["terminal_within_horizon"].item() == 1.0


def test_ratio1_wan_vae_contract_is_nine_latent_frames() -> None:
    contract = build_video_latent_shape_contract(
        {
            "num_frames": 33,
            "action_video_freq_ratio": 1,
            "video_size": [224, 448],
        }
    )
    assert contract["sampled_video_frames"] == 33
    assert contract["vae_temporal_downsample_factor"] == 4
    assert contract["expected_latent_frames"] == 9
    assert contract["expected_latent_channels"] == 16
    assert contract["expected_latent_height"] == 28
    assert contract["expected_latent_width"] == 56

    ratio4_contract = build_video_latent_shape_contract(
        {"num_frames": 33, "action_video_freq_ratio": 4}
    )
    assert ratio4_contract["sampled_video_frames"] == 9
    assert ratio4_contract["expected_latent_frames"] == 3


def test_cache_metadata_and_tensor_reject_ratio4_temporal_shape() -> None:
    ratio4_meta = build_canonical_video_latent_meta_payload(
        format_name="lightwam_video_latent_cache_sharded_v1",
        storage_format="sharded_v1",
        video_only=True,
        shard_size=1024,
        cache_dtype="bfloat16",
        mixed_precision="bf16",
        tiled=False,
        model_cfg={"video_backbone_type": "wan2_1_t2v"},
        data_train_cfg={"num_frames": 33, "action_video_freq_ratio": 4},
    )
    with pytest.raises(ValueError, match="action_video_freq_ratio mismatch"):
        validate_video_latent_cache_metadata(
            ratio4_meta,
            expected_num_frames=33,
            expected_action_video_freq_ratio=1,
        )

    dataset = object.__new__(RobotVideoDataset)
    dataset.expected_latent_frames = 9
    dataset.expected_latent_channels = 16
    dataset.expected_latent_height = 2
    dataset.expected_latent_width = 2
    dataset.num_frames = 33
    dataset.action_video_freq_ratio = 1
    dataset.vae_temporal_downsample_factor = 4
    valid = dataset._validate_video_latents(
        torch.zeros(16, 9, 2, 2),
        "ratio1.pt",
    )
    assert valid.shape == (16, 9, 2, 2)
    with pytest.raises(ValueError, match="shape mismatch"):
        dataset._validate_video_latents(
            torch.zeros(16, 3, 2, 2),
            "ratio4.pt",
        )


def test_precompute_shell_requires_independent_ratio1_cache() -> None:
    env = os.environ.copy()
    env.update(
        {
            "RUN_TEXT": "false",
            "RUN_VIDEO": "false",
            "ACTION_VIDEO_FREQ_RATIO": "1",
            "LATENT_CACHE_DIR": "/tmp/model4_test_cache_ratio1",
        }
    )
    accepted = subprocess.run(
        ["bash", str(PRECOMPUTE_SCRIPT), "libero_spatial"],
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert accepted.returncode == 0, accepted.stderr
    assert "action_video_freq_ratio=1" in accepted.stdout

    env["LATENT_CACHE_DIR"] = "/tmp/libero_spatial_2cam224"
    rejected = subprocess.run(
        ["bash", str(PRECOMPUTE_SCRIPT), "libero_spatial"],
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert "ratio1 marker" in rejected.stderr

    env["LATENT_CACHE_DIR"] = "/tmp/model4_test_cache_ratio1"
    env["ACTION_VIDEO_FREQ_RATIO"] = "4"
    rejected_ratio = subprocess.run(
        ["bash", str(PRECOMPUTE_SCRIPT), "libero_spatial"],
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert rejected_ratio.returncode != 0
    assert "requires ACTION_VIDEO_FREQ_RATIO=1" in rejected_ratio.stderr
