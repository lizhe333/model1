"""Model1 policies that adapt Wan Video-DiT features to VLA-Adapter action heads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .constants import VLA_ACTION_DIM, VLA_NUM_ACTIONS_CHUNK, VLA_NUM_ACTION_TOKENS

class ProprioProjector(nn.Module):
    def __init__(self, proprio_dim: int, hidden_dim: int, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        self.linear = nn.Linear(proprio_dim, hidden_dim, bias=enabled)
        if not enabled:
            nn.init.zeros_(self.linear.weight)
            self.linear.weight.requires_grad_(False)

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            proprio = torch.zeros_like(proprio)
        return self.linear(proprio.to(dtype=self.linear.weight.dtype))


class WanVLAFeatureAdapter(nn.Module):
    """Project Wan tokens into VLA-Adapter hidden states plus action queries."""

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int,
        vla_layers: int,
        action_tokens: int,
        source_state_count: int = 1,
        task_tokens_per_state: int | None = None,
        use_action_queries: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_action_queries = use_action_queries
        self.vla_layers = vla_layers
        self.source_state_count = source_state_count
        self.task_tokens_per_state = task_tokens_per_state
        self.token_proj = nn.Linear(token_dim, hidden_dim)
        self.token_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_embed = nn.Parameter(torch.zeros(1, vla_layers, 1, hidden_dim))
        self.action_queries = nn.Parameter(torch.randn(1, action_tokens, hidden_dim) * 0.02)
        source_indices = self._layer_source_indices(vla_layers, source_state_count)
        self.register_buffer("layer_source_indices", source_indices, persistent=False)
        if not use_action_queries:
            self.action_queries.requires_grad_(False)

    @staticmethod
    def _layer_source_indices(vla_layers: int, source_state_count: int) -> torch.Tensor:
        if source_state_count <= 1:
            return torch.zeros(vla_layers, dtype=torch.long)
        values = torch.linspace(0, source_state_count - 1, steps=vla_layers)
        return values.round().long().clamp_(0, source_state_count - 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.source_state_count > 1:
            if self.task_tokens_per_state is None:
                raise ValueError("task_tokens_per_state must be set for layered Wan states")
            expected_tokens = self.source_state_count * self.task_tokens_per_state
            if tokens.shape[1] != expected_tokens:
                raise ValueError(f"Expected {expected_tokens} tokens, got {tokens.shape[1]}")
            layered = tokens.float().reshape(tokens.shape[0], self.source_state_count, self.task_tokens_per_state, tokens.shape[-1])
            projected = self.dropout(self.token_norm(self.token_proj(layered)))
            task_tokens = projected[:, self.layer_source_indices]
        else:
            task_tokens = self.dropout(self.token_norm(self.token_proj(tokens.float())))
            task_tokens = task_tokens.unsqueeze(1).expand(-1, self.vla_layers, -1, -1)
        action_queries = self.action_queries.expand(tokens.shape[0], -1, -1)
        if not self.use_action_queries:
            action_queries = torch.zeros_like(action_queries)
        action_tokens = action_queries.unsqueeze(1).expand(-1, self.vla_layers, -1, -1)
        return torch.cat([task_tokens, action_tokens], dim=2) + self.layer_embed


class WanVLAAdapterPolicy(nn.Module):
    def __init__(
        self,
        *,
        token_dim: int,
        hidden_dim: int,
        vla_layers: int,
        action_head_cls: type[nn.Module],
        num_task_tokens: int,
        proprio_dim: int,
        source_state_count: int,
        use_action_queries: bool,
        use_proprio: bool,
        use_pro_version: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.wrapper = WanVLAFeatureAdapter(
            token_dim=token_dim,
            hidden_dim=hidden_dim,
            vla_layers=vla_layers,
            action_tokens=VLA_NUM_ACTION_TOKENS,
            source_state_count=source_state_count,
            task_tokens_per_state=num_task_tokens,
            use_action_queries=use_action_queries,
            dropout=dropout,
        )
        self.action_head = action_head_cls(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            action_dim=VLA_ACTION_DIM,
            num_task_tokens=num_task_tokens,
            use_pro_version=use_pro_version,
        )
        self.proprio_projector = ProprioProjector(proprio_dim, hidden_dim, enabled=use_proprio)

    def forward(self, tokens: torch.Tensor, proprio: torch.Tensor, phase: str) -> torch.Tensor:
        multi_layer_hidden = self.wrapper(tokens)
        return self.action_head.predict_action(
            multi_layer_hidden,
            proprio=proprio,
            proprio_projector=self.proprio_projector,
            phase=phase,
        ).float()


class PooledMLPPolicy(nn.Module):
    def __init__(self, pooled_dim: int, proprio_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(pooled_dim + proprio_dim),
            nn.Linear(pooled_dim + proprio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, VLA_NUM_ACTIONS_CHUNK * VLA_ACTION_DIM),
        )

    def forward(self, pooled: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        out = self.net(torch.cat([pooled.float(), proprio.float()], dim=-1))
        return out.view(-1, VLA_NUM_ACTIONS_CHUNK, VLA_ACTION_DIM)

def build_policy(variant: str, config: dict[str, Any], token_dim: int, pooled_dim: int, action_head_cls: type[nn.Module]) -> tuple[nn.Module, str]:
    cfg = config["adapter"]
    if variant == "vla_adapter_bridge":
        return (
            WanVLAAdapterPolicy(
                token_dim=token_dim,
                hidden_dim=int(cfg["hidden_dim"]),
                vla_layers=int(cfg["vla_layers"]),
                action_head_cls=action_head_cls,
                num_task_tokens=int(config["num_task_tokens_resolved"]),
                proprio_dim=int(config["proprio_dim"]),
                source_state_count=int(config.get("source_state_count_resolved", 1)),
                use_action_queries=True,
                use_proprio=True,
                use_pro_version=bool(cfg.get("use_pro_version", False)),
                dropout=float(cfg["dropout"]),
            ),
            "main_vla_adapter_exact_l1_head",
        )
    if variant == "random_hidden_bridge":
        return (
            WanVLAAdapterPolicy(
                token_dim=token_dim,
                hidden_dim=int(cfg["hidden_dim"]),
                vla_layers=int(cfg["vla_layers"]),
                action_head_cls=action_head_cls,
                num_task_tokens=int(config["num_task_tokens_resolved"]),
                proprio_dim=int(config["proprio_dim"]),
                source_state_count=int(config.get("source_state_count_resolved", 1)),
                use_action_queries=True,
                use_proprio=True,
                use_pro_version=bool(cfg.get("use_pro_version", False)),
                dropout=float(cfg["dropout"]),
            ),
            "random_hidden_control_exact_l1_head",
        )
    if variant == "no_action_query":
        return (
            WanVLAAdapterPolicy(
                token_dim=token_dim,
                hidden_dim=int(cfg["hidden_dim"]),
                vla_layers=int(cfg["vla_layers"]),
                action_head_cls=action_head_cls,
                num_task_tokens=int(config["num_task_tokens_resolved"]),
                proprio_dim=int(config["proprio_dim"]),
                source_state_count=int(config.get("source_state_count_resolved", 1)),
                use_action_queries=False,
                use_proprio=True,
                use_pro_version=bool(cfg.get("use_pro_version", False)),
                dropout=float(cfg["dropout"]),
            ),
            "ablation_no_learned_action_query",
        )
    if variant == "no_proprio":
        return (
            WanVLAAdapterPolicy(
                token_dim=token_dim,
                hidden_dim=int(cfg["hidden_dim"]),
                vla_layers=int(cfg["vla_layers"]),
                action_head_cls=action_head_cls,
                num_task_tokens=int(config["num_task_tokens_resolved"]),
                proprio_dim=int(config["proprio_dim"]),
                source_state_count=int(config.get("source_state_count_resolved", 1)),
                use_action_queries=True,
                use_proprio=False,
                use_pro_version=bool(cfg.get("use_pro_version", False)),
                dropout=float(cfg["dropout"]),
            ),
            "ablation_no_proprio",
        )
    if variant == "pooled_mlp":
        return (
            PooledMLPPolicy(
                pooled_dim=pooled_dim,
                proprio_dim=int(config["proprio_dim"]),
                hidden_dim=int(cfg["pooled_mlp_hidden_dim"]),
                dropout=float(cfg["dropout"]),
            ),
            "plain_pooled_mlp_baseline",
        )
    raise ValueError(f"Unsupported model1 variant: {variant}")

def load_wan_vla_policy(config: dict[str, Any], token_dim: int, action_head_cls: type[nn.Module], checkpoint_path: Path) -> nn.Module:
    model, _ = build_policy("vla_adapter_bridge", config, token_dim, pooled_dim=0, action_head_cls=action_head_cls)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
        state_dict = checkpoint["policy_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"VLA bridge checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model
