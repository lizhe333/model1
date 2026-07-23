"""Task-conditioned scoring of action-conditioned predicted future latents."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_position_embedding(
    length: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a stable float position encoding without integer truncation."""
    if length <= 0 or width <= 0:
        raise ValueError("position length and width must be positive")
    half_width = max(width // 2, 1)
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    exponent = torch.arange(half_width, device=device, dtype=torch.float32)
    exponent = exponent / max(half_width - 1, 1)
    frequencies = torch.exp(-torch.log(torch.tensor(10000.0, device=device)) * exponent)
    embedding = torch.cat(
        [torch.sin(positions * frequencies), torch.cos(positions * frequencies)],
        dim=1,
    )
    if int(embedding.shape[1]) < width:
        embedding = F.pad(embedding, (0, width - int(embedding.shape[1])))
    return embedding[:, :width].to(dtype=dtype)


class OutcomeValueBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_multiplier: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_multiplier),
            nn.SiLU(),
            nn.Linear(hidden_dim * ffn_multiplier, hidden_dim),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        cross, _ = self.cross_attention(
            self.query_norm(queries),
            self.memory_norm(memory),
            self.memory_norm(memory),
            need_weights=False,
        )
        queries = queries + cross
        self_attended, _ = self.self_attention(
            self.self_norm(queries),
            self.self_norm(queries),
            self.self_norm(queries),
            need_weights=False,
        )
        queries = queries + self_attended
        return queries + self.ffn(self.ffn_norm(queries))


class OutcomeValueHead(nn.Module):
    """Score a candidate through the future latent that Wan predicts for it."""

    def __init__(
        self,
        *,
        latent_channels: int,
        query_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        num_outcome_queries: int = 16,
        ffn_multiplier: int = 4,
        spatial_patch_size: int = 2,
        terminal_score_weight: float = 0.25,
    ) -> None:
        super().__init__()
        if latent_channels <= 0 or query_dim <= 0:
            raise ValueError("latent_channels and query_dim must be positive")
        if hidden_dim < 3 or num_layers <= 0:
            raise ValueError("hidden_dim must be at least 3 and num_layers must be positive")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if spatial_patch_size <= 0:
            raise ValueError("spatial_patch_size must be positive")

        self.latent_channels = int(latent_channels)
        self.query_dim = int(query_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.num_outcome_queries = int(num_outcome_queries)
        self.ffn_multiplier = int(ffn_multiplier)
        self.spatial_patch_size = int(spatial_patch_size)
        self.terminal_score_weight = float(terminal_score_weight)

        self.latent_encoder = nn.Conv3d(
            self.latent_channels,
            self.hidden_dim,
            kernel_size=(1, self.spatial_patch_size, self.spatial_patch_size),
            stride=(1, self.spatial_patch_size, self.spatial_patch_size),
        )
        self.latent_norm = nn.LayerNorm(self.hidden_dim)
        self.query_projection = nn.Linear(self.query_dim, self.hidden_dim)
        self.query_norm = nn.LayerNorm(self.hidden_dim)
        self.memory_type_embeddings = nn.Parameter(torch.zeros(1, 2, 1, self.hidden_dim))
        self.outcome_queries = nn.Parameter(
            torch.randn(1, self.num_outcome_queries, self.hidden_dim) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                OutcomeValueBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    ffn_multiplier=self.ffn_multiplier,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.progress_head = nn.Linear(self.hidden_dim, 1)
        self.terminal_head = nn.Linear(self.hidden_dim, 1)

    def config_dict(self) -> dict[str, Any]:
        return {
            "latent_channels": self.latent_channels,
            "query_dim": self.query_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "num_outcome_queries": self.num_outcome_queries,
            "ffn_multiplier": self.ffn_multiplier,
            "spatial_patch_size": self.spatial_patch_size,
            "terminal_score_weight": self.terminal_score_weight,
            "position_encoding": "disjoint_axis_sinusoidal",
            "raw_candidate_action_input": False,
        }

    def forward(
        self,
        *,
        future_latents: torch.Tensor,
        query_memory: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if future_latents.ndim != 5 or future_latents.shape[1] != self.latent_channels:
            raise ValueError(
                "future_latents must be "
                f"[B,{self.latent_channels},T,H,W], got {tuple(future_latents.shape)}"
            )
        batch_size = int(future_latents.shape[0])
        if query_memory.ndim != 3 or tuple(query_memory.shape[:1]) != (batch_size,):
            raise ValueError("query_memory must be [B,Q,D] and align with future_latents")
        if int(query_memory.shape[2]) != self.query_dim:
            raise ValueError(
                f"query_memory width must be {self.query_dim}, got {query_memory.shape[2]}"
            )
        latent_grid = self.latent_encoder(future_latents)
        _, _, latent_t, latent_h, latent_w = latent_grid.shape
        latent_grid = latent_grid.permute(0, 2, 3, 4, 1).contiguous()
        temporal_width = self.hidden_dim // 3
        height_width = self.hidden_dim // 3
        width_width = self.hidden_dim - temporal_width - height_width
        temporal_position = F.pad(
            sinusoidal_position_embedding(
                latent_t,
                temporal_width,
                device=latent_grid.device,
                dtype=latent_grid.dtype,
            ),
            (0, self.hidden_dim - temporal_width),
        ).view(1, latent_t, 1, 1, self.hidden_dim)
        height_position = F.pad(
            sinusoidal_position_embedding(
                latent_h,
                height_width,
                device=latent_grid.device,
                dtype=latent_grid.dtype,
            ),
            (temporal_width, width_width),
        ).view(1, 1, latent_h, 1, self.hidden_dim)
        width_position = F.pad(
            sinusoidal_position_embedding(
                latent_w,
                width_width,
                device=latent_grid.device,
                dtype=latent_grid.dtype,
            ),
            (temporal_width + height_width, 0),
        ).view(1, 1, 1, latent_w, self.hidden_dim)
        latent_grid = latent_grid + temporal_position + height_position + width_position
        latent_tokens = latent_grid.flatten(1, 3)
        latent_tokens = self.latent_norm(latent_tokens)
        query_tokens = self.query_norm(self.query_projection(query_memory))

        latent_tokens = latent_tokens + self.memory_type_embeddings[:, 0]
        query_tokens = query_tokens + self.memory_type_embeddings[:, 1]
        memory = torch.cat([latent_tokens, query_tokens], dim=1)

        outcome_queries = self.outcome_queries.expand(batch_size, -1, -1)
        for block in self.blocks:
            outcome_queries = block(outcome_queries, memory)
        pooled = self.output_norm(outcome_queries).mean(dim=1)
        progress_logit = self.progress_head(pooled).squeeze(-1)
        terminal_logit = self.terminal_head(pooled).squeeze(-1)
        score = progress_logit + self.terminal_score_weight * terminal_logit
        return {
            "progress_logit": progress_logit,
            "terminal_logit": terminal_logit,
            "score": score,
        }
