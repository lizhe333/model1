"""LoRA modules and injection helpers for Wan Video-DiT layers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

class LoRALinear(nn.Module):
    """LoRA wrapper for frozen Wan Linear layers."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)
        self.down.to(device=base.weight.device)
        self.up.to(device=base.weight.device)
        self.scale = float(alpha) / float(rank)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.up(self.down(self.dropout(x.float()))) * self.scale
        return base_out + lora_out.to(dtype=base_out.dtype)

def get_child_module(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def install_wan_lora(
    dit: nn.Module,
    *,
    block_indices: list[int],
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> list[dict[str, Any]]:
    installed: list[dict[str, Any]] = []
    for param in dit.parameters():
        param.requires_grad_(False)
    for block_index in block_indices:
        if block_index < 0 or block_index >= len(dit.blocks):
            raise ValueError(f"LoRA block index {block_index} outside [0, {len(dit.blocks) - 1}]")
        block = dit.blocks[block_index]
        for rel_path in target_modules:
            parent, attr = get_child_module(block, rel_path)
            base = getattr(parent, attr)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"LoRA target blocks.{block_index}.{rel_path} is not nn.Linear: {type(base)}")
            wrapped = LoRALinear(base, rank=rank, alpha=alpha, dropout=dropout)
            setattr(parent, attr, wrapped)
            installed.append(
                {
                    "module": f"blocks.{block_index}.{rel_path}",
                    "rank": int(rank),
                    "alpha": float(alpha),
                    "dropout": float(dropout),
                    "base_in_features": int(base.in_features),
                    "base_out_features": int(base.out_features),
                    "trainable_params": int(sum(p.numel() for p in wrapped.parameters() if p.requires_grad)),
                }
            )
    return installed


def trainable_named_parameters(module: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, param) for name, param in module.named_parameters() if param.requires_grad]
