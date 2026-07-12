"""Small data containers shared across bridge modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

@dataclass(frozen=True)
class TrajectorySplit:
    train_idx: list[int]
    dev_idx: list[int]
    test_idx: list[int]
    train_groups: list[str]
    dev_groups: list[str]
    test_groups: list[str]


@dataclass
class PolicyRuntime:
    variant: str
    role: str
    model: nn.Module | None
    trainable_params: int
    first_grad_norm: float
    best_epoch: int
    curves: list[dict[str, Any]]
    pred_actions: torch.Tensor
