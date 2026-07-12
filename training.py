"""Training and prediction loops shared by frozen and LoRA bridge runs."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn

from i003_wam_probe.data import SmokeSample

from .datasets import differentiable_wan_tokens_batch
from .models import build_policy
from .types import TrajectorySplit, PolicyRuntime
from .utils import count_trainable

def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(device=pred.device, dtype=pred.dtype).unsqueeze(-1)
    denom = (valid.sum() * pred.shape[-1]).clamp_min(1.0)
    return (torch.abs(pred - target.to(pred.device)) * valid).sum() / denom


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(device=pred.device, dtype=pred.dtype).unsqueeze(-1)
    denom = (valid.sum() * pred.shape[-1]).clamp_min(1.0)
    return (((pred - target.to(pred.device)) ** 2) * valid).sum() / denom

def forward_variant(model: nn.Module, variant: str, tokens: torch.Tensor, pooled: torch.Tensor, proprio: torch.Tensor, phase: str) -> torch.Tensor:
    if variant == "pooled_mlp":
        return model(pooled, proprio)
    return model(tokens, proprio, phase=phase)


def predict_all(
    model: nn.Module,
    variant: str,
    tokens: torch.Tensor,
    pooled: torch.Tensor,
    proprio: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    preds: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, tokens.shape[0], batch_size):
            end = min(tokens.shape[0], start + batch_size)
            pred = forward_variant(
                model,
                variant,
                tokens[start:end].to(device),
                pooled[start:end].to(device),
                proprio[start:end].to(device),
                phase="Inference",
            )
            preds.append(pred.detach().cpu().float())
    return torch.cat(preds, dim=0)


def evaluate_loss(
    model: nn.Module,
    variant: str,
    tokens: torch.Tensor,
    pooled: torch.Tensor,
    proprio: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    indices: list[int],
    batch_size: int,
    device: torch.device,
) -> float:
    pred = predict_subset(model, variant, tokens, pooled, proprio, indices, batch_size, device)
    target = targets[torch.tensor(indices, dtype=torch.long)]
    mask = masks[torch.tensor(indices, dtype=torch.long)]
    return float(masked_l1(pred, target, mask).item())


def predict_subset(
    model: nn.Module,
    variant: str,
    tokens: torch.Tensor,
    pooled: torch.Tensor,
    proprio: torch.Tensor,
    indices: list[int],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    idx = torch.tensor(indices, dtype=torch.long)
    return predict_all(model, variant, tokens[idx], pooled[idx], proprio[idx], batch_size, device)


def train_variant(
    *,
    variant: str,
    tokens: torch.Tensor,
    pooled: torch.Tensor,
    proprio: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    split: TrajectorySplit,
    config: dict[str, Any],
    action_head_cls: type[nn.Module],
    device: torch.device,
    seed_offset: int,
) -> PolicyRuntime:
    cfg = config["adapter"]
    seed = int(config["seed"]) + seed_offset
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, role = build_policy(variant, config, tokens.shape[-1], pooled.shape[-1], action_head_cls)
    model = model.to(device)
    trainable_params = count_trainable(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    batch_size = int(cfg["batch_size"])
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_dev = float("inf")
    first_grad_norm = 0.0
    patience_left = int(cfg["patience"])
    curves: list[dict[str, Any]] = []
    train_tensor = torch.tensor(split.train_idx, dtype=torch.long)

    train_tokens = tokens
    if variant == "random_hidden_bridge":
        generator = torch.Generator(device="cpu").manual_seed(seed + 77)
        train_tokens = torch.randn(tokens.shape, generator=generator, dtype=tokens.dtype)

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        generator = torch.Generator(device="cpu").manual_seed(seed + epoch)
        shuffled = train_tensor[torch.randperm(train_tensor.numel(), generator=generator)].tolist()
        running = 0.0
        seen = 0
        epoch_start = time.time()
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            idx = torch.tensor(batch, dtype=torch.long)
            pred = forward_variant(
                model,
                variant,
                train_tokens[idx].to(device),
                pooled[idx].to(device),
                proprio[idx].to(device),
                phase="Training",
            )
            loss = masked_l1(pred, targets[idx].to(device), masks[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_sq = torch.tensor(0.0, device=device)
            for param in model.parameters():
                if param.grad is not None:
                    grad_sq = grad_sq + param.grad.detach().float().pow(2).sum()
            grad_norm = float(torch.sqrt(grad_sq).item())
            if first_grad_norm == 0.0:
                first_grad_norm = grad_norm
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip_norm"]))
            optimizer.step()
            running += float(loss.detach().item()) * len(batch)
            seen += len(batch)
            curves.append(
                {
                    "variant": variant,
                    "epoch": epoch,
                    "step": len(curves) + 1,
                    "split": "train",
                    "loss_l1": float(loss.detach().item()),
                    "learning_rate": float(cfg["learning_rate"]),
                    "wall_seconds": time.time() - epoch_start,
                }
            )
        train_loss = running / max(seen, 1)
        dev_loss = evaluate_loss(model, variant, train_tokens, pooled, proprio, targets, masks, split.dev_idx, batch_size, device)
        curves.append(
            {
                "variant": variant,
                "epoch": epoch,
                "step": len(curves) + 1,
                "split": "dev",
                "loss_l1": dev_loss,
                "learning_rate": float(cfg["learning_rate"]),
                "wall_seconds": time.time() - epoch_start,
            }
        )
        if dev_loss < best_dev - 1e-8 or best_state is None:
            best_dev = dev_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = int(cfg["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
        _ = train_loss

    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {variant}")
    model.load_state_dict(best_state)
    pred_tokens = train_tokens if variant == "random_hidden_bridge" else tokens
    preds = predict_all(model, variant, pred_tokens, pooled, proprio, batch_size, device)
    return PolicyRuntime(variant, role, model, trainable_params, first_grad_norm, best_epoch, curves, preds)


def action_mean_runtime(targets: torch.Tensor, masks: torch.Tensor, split: TrajectorySplit) -> PolicyRuntime:
    valid = masks[torch.tensor(split.train_idx, dtype=torch.long)].float().unsqueeze(-1)
    train_targets = targets[torch.tensor(split.train_idx, dtype=torch.long)]
    mean = (train_targets * valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1.0)
    pred = mean.unsqueeze(0).expand(targets.shape[0], -1, -1).contiguous()
    return PolicyRuntime("action_mean", "action_mean_baseline", None, 0, 0.0, 0, [], pred.float())


def zero_runtime(targets: torch.Tensor) -> PolicyRuntime:
    return PolicyRuntime("zero_action", "zero_action_baseline", None, 0, 0.0, 0, [], torch.zeros_like(targets))

def normalize_trainable_wan_tokens(
    dit: nn.Module,
    samples: list[SmokeSample],
    config: dict[str, Any],
    *,
    token_mean: torch.Tensor,
    token_std: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    raw = differentiable_wan_tokens_batch(dit, samples, config, device=device, dtype=dtype)
    return (raw.float() - token_mean.to(device=device)) / token_std.to(device=device)


def predict_lora_policy(
    policy: nn.Module,
    dit: nn.Module,
    samples: list[SmokeSample],
    indices: list[int],
    config: dict[str, Any],
    *,
    token_mean: torch.Tensor,
    token_std: torch.Tensor,
    proprio: torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    policy.eval()
    dit.eval()
    preds: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch_samples = [samples[index] for index in batch_indices]
            tokens = normalize_trainable_wan_tokens(
                dit,
                batch_samples,
                config,
                token_mean=token_mean,
                token_std=token_std,
                device=device,
                dtype=dtype,
            )
            pred = policy(tokens, proprio[torch.tensor(batch_indices, dtype=torch.long)].to(device), phase="Inference")
            preds.append(pred.detach().cpu().float())
    return torch.cat(preds, dim=0)


def evaluate_lora_loss(
    policy: nn.Module,
    dit: nn.Module,
    samples: list[SmokeSample],
    indices: list[int],
    config: dict[str, Any],
    *,
    token_mean: torch.Tensor,
    token_std: torch.Tensor,
    proprio: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    pred = predict_lora_policy(
        policy,
        dit,
        samples,
        indices,
        config,
        token_mean=token_mean,
        token_std=token_std,
        proprio=proprio,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
    idx = torch.tensor(indices, dtype=torch.long)
    return float(masked_l1(pred, targets[idx], masks[idx]).item())
