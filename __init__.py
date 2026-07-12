"""Model1: Wan Video-DiT hidden states adapted to VLA-Adapter action heads."""

from __future__ import annotations

from i003_wam_probe.wan21_features import build_wan21_dit, torch_dtype_from_name

from .action_heads import load_vla_action_head_cls
from .artifacts import write_config_snapshot, write_environment, write_json, write_repo_snapshot
from .constants import REPO_ROOT, VLA_ACTION_DIM, VLA_NUM_ACTIONS_CHUNK, VLA_NUM_ACTION_TOKENS
from .datasets import fit_standardizer, load_proprio_rows, load_training_samples, prepare_features
from .lora import LoRALinear, install_wan_lora
from .lora_training import run_lora_cli, run_lora_training
from .models import WanVLAAdapterPolicy, WanVLAFeatureAdapter, load_wan_vla_policy
from .runner import run_frozen_bridge_cli, run_frozen_bridge_training
from .training import normalize_trainable_wan_tokens, predict_lora_policy
from .types import PolicyRuntime, TrajectorySplit

__all__ = [
    "LoRALinear",
    "PolicyRuntime",
    "REPO_ROOT",
    "TrajectorySplit",
    "VLA_ACTION_DIM",
    "VLA_NUM_ACTIONS_CHUNK",
    "VLA_NUM_ACTION_TOKENS",
    "WanVLAAdapterPolicy",
    "WanVLAFeatureAdapter",
    "build_wan21_dit",
    "fit_standardizer",
    "install_wan_lora",
    "load_proprio_rows",
    "load_training_samples",
    "load_vla_action_head_cls",
    "load_wan_vla_policy",
    "normalize_trainable_wan_tokens",
    "predict_lora_policy",
    "prepare_features",
    "run_frozen_bridge_cli",
    "run_frozen_bridge_training",
    "run_lora_cli",
    "run_lora_training",
    "torch_dtype_from_name",
    "write_config_snapshot",
    "write_environment",
    "write_json",
    "write_repo_snapshot",
]
