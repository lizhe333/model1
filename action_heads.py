"""Load VLA-Adapter action heads used by model1."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from torch import nn

from .constants import VLA_ACTION_DIM, VLA_NUM_ACTIONS_CHUNK, VLA_NUM_ACTION_TOKENS

def load_vla_action_head_cls(vla_adapter_root: Path) -> type[nn.Module]:
    action_heads_path = vla_adapter_root / "prismatic" / "models" / "action_heads.py"
    if not action_heads_path.exists():
        raise FileNotFoundError(f"Missing VLA-Adapter action head source: {action_heads_path}")

    old_modules = {name: sys.modules.get(name) for name in ["prismatic", "prismatic.vla", "prismatic.vla.constants"]}
    prismatic = types.ModuleType("prismatic")
    vla_pkg = types.ModuleType("prismatic.vla")
    constants = types.ModuleType("prismatic.vla.constants")
    constants.ACTION_DIM = VLA_ACTION_DIM
    constants.ACTION_TOKEN_BEGIN_IDX = 151386
    constants.IGNORE_INDEX = -100
    constants.NUM_ACTIONS_CHUNK = VLA_NUM_ACTIONS_CHUNK
    constants.NUM_TOKENS = VLA_NUM_ACTION_TOKENS
    constants.PROPRIO_DIM = 8
    constants.STOP_INDEX = 2
    sys.modules["prismatic"] = prismatic
    sys.modules["prismatic.vla"] = vla_pkg
    sys.modules["prismatic.vla.constants"] = constants
    try:
        spec = importlib.util.spec_from_file_location("_model1_vla_action_heads", action_heads_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec for {action_heads_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.L1RegressionActionHead
    finally:
        for name, old in old_modules.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
