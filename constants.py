"""Shared contracts for model1."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VLA_NUM_ACTION_TOKENS = 64
VLA_NUM_ACTIONS_CHUNK = 8
VLA_ACTION_DIM = 7
