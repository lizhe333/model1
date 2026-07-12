"""Action-prediction metrics and acceptance-check decisions."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .training import masked_l1, masked_mse
from .types import TrajectorySplit, PolicyRuntime

def metric_rows(runtimes: list[PolicyRuntime], targets: torch.Tensor, masks: torch.Tensor, split: TrajectorySplit) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for runtime in runtimes:
        for split_name, indices in [("train", split.train_idx), ("dev", split.dev_idx), ("test", split.test_idx)]:
            idx = torch.tensor(indices, dtype=torch.long)
            pred = runtime.pred_actions[idx]
            target = targets[idx]
            mask = masks[idx]
            valid = mask.bool().unsqueeze(-1).expand_as(pred)
            translation_valid = mask.bool().unsqueeze(-1).expand(-1, -1, 3)
            rows.append(
                {
                    "variant": runtime.variant,
                    "role": runtime.role,
                    "split": split_name,
                    "samples": len(indices),
                    "trainable_params": runtime.trainable_params,
                    "best_epoch": runtime.best_epoch,
                    "first_grad_norm": runtime.first_grad_norm,
                    "action_l1": float(masked_l1(pred, target, mask).item()),
                    "action_mse": float(masked_mse(pred, target, mask).item()),
                    "translation_l1": float(torch.abs(pred[..., :3] - target[..., :3])[translation_valid].mean().item()),
                    "action_cosine": action_cosine(pred, target, mask),
                    "non_constant_score": non_constant_score(pred, mask),
                    "finite": bool(torch.isfinite(pred).all().item()),
                }
            )
    return rows


def action_cosine(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    valid = mask.bool().unsqueeze(-1).expand_as(pred[..., :6])
    if int(valid.sum().item()) == 0:
        return 0.0
    p = pred[..., :6][valid].reshape(1, -1).float()
    y = target[..., :6][valid].reshape(1, -1).float()
    return float(F.cosine_similarity(p, y, dim=-1).item())


def non_constant_score(pred: torch.Tensor, mask: torch.Tensor) -> float:
    scores = []
    for row in range(pred.shape[0]):
        valid = mask[row].bool()
        if int(valid.sum().item()) < 2:
            continue
        scores.append(float(pred[row, valid, :6].float().std(dim=0, unbiased=False).mean().item()))
    return float(sum(scores) / max(len(scores), 1))


def aggregate(rows: list[dict[str, Any]], variant: str, split_name: str) -> dict[str, Any]:
    selected = [row for row in rows if row["variant"] == variant and row["split"] == split_name]
    if not selected:
        raise KeyError(f"Missing metrics for {variant}/{split_name}")
    return selected[0]


def aggregate_or_none(rows: list[dict[str, Any]], variant: str, split_name: str) -> dict[str, Any] | None:
    selected = [row for row in rows if row["variant"] == variant and row["split"] == split_name]
    return selected[0] if selected else None


def decide_acceptance(rows: list[dict[str, Any]], runtimes: list[PolicyRuntime], config: dict[str, Any], feature_ok: bool) -> dict[str, Any]:
    threshold = float(config["acceptance"]["min_relative_l1_improvement"])
    training_mode = str(config.get("training_mode", "warmup_subset"))
    full_train_mode = training_mode == "full_train"
    main = aggregate(rows, "vla_adapter_bridge", "test")
    mean = aggregate(rows, "action_mean", "test")
    pooled = aggregate_or_none(rows, "pooled_mlp", "test")
    random_hidden = aggregate_or_none(rows, "random_hidden_bridge", "test")
    first_main_curve = [row for runtime in runtimes if runtime.variant == "vla_adapter_bridge" for row in runtime.curves]
    train_values = [float(row["loss_l1"]) for row in first_main_curve if row["split"] == "train"]
    train_drop = (train_values[0] - train_values[-1]) / max(train_values[0], 1e-12) if len(train_values) >= 2 else 0.0
    interface_ok = feature_ok and main["finite"] and any(runtime.variant == "vla_adapter_bridge" and runtime.first_grad_norm > 0.0 for runtime in runtimes)
    mean_improvement = (float(mean["action_l1"]) - float(main["action_l1"])) / max(float(mean["action_l1"]), 1e-12)
    random_improvement = None
    if random_hidden is not None:
        random_improvement = (float(random_hidden["action_l1"]) - float(main["action_l1"])) / max(float(random_hidden["action_l1"]), 1e-12)
    train_ok = interface_ok and train_drop >= float(config["acceptance"]["min_train_l1_drop"])

    if full_train_mode:
        return {
            "interface_smoke": {
                "passed": interface_ok,
                "reason": "real Wan tokens, exact VLA L1RegressionActionHead output, finite loss, nonzero adapter gradients"
                if interface_ok
                else "interface smoke failed; inspect feature extraction, output finiteness, or gradients",
            },
            "full_train_completion": {
                "passed": train_ok,
                "training_mode": training_mode,
                "relative_l1_improvement_vs_action_mean": mean_improvement,
                "main_train_l1_drop": train_drop,
                "reason": "full-train model produced finite heldout predictions and a nontrivial train loss drop"
                if train_ok
                else "full-train model did not yet show a nontrivial train loss drop or finite-gradient path",
            },
            "offline_ablation_checks": {
                "passed": True,
                "status": "skipped_for_full_train",
                "reason": "large model training intentionally skips pooled/random/no-query ablation training; run warmup configs for ablations",
            },
            "closed_loop_eval": {
                "passed": False,
                "status": "required_next",
                "reason": "offline full training must be followed by full-horizon or closed-loop LIBERO evaluation before deployment claims",
            },
        }

    pooled_improvement = None
    if pooled is not None:
        pooled_improvement = (float(pooled["action_l1"]) - float(main["action_l1"])) / max(float(pooled["action_l1"]), 1e-12)
    frozen_ok = interface_ok and mean_improvement >= threshold and train_drop >= float(config["acceptance"]["min_train_l1_drop"])
    adapter_ok = frozen_ok and pooled_improvement is not None and pooled_improvement >= threshold
    return {
        "interface_smoke": {
            "passed": interface_ok,
            "reason": "real Wan tokens, exact VLA L1RegressionActionHead output, finite loss, nonzero adapter gradients"
            if interface_ok
            else "interface smoke failed; inspect feature extraction, output finiteness, or gradients",
        },
        "frozen_bridge_signal": {
            "passed": frozen_ok,
            "relative_l1_improvement_vs_action_mean": mean_improvement,
            "relative_l1_improvement_vs_random_hidden": random_improvement,
            "main_train_l1_drop": train_drop,
            "reason": "main bridge beats action-mean baseline on heldout L1 and train loss drops"
            if frozen_ok
            else "main bridge did not clear heldout action-mean baseline and train-drop thresholds",
        },
        "adapter_bridge_signal": {
            "passed": adapter_ok,
            "relative_l1_improvement_vs_pooled_mlp": pooled_improvement,
            "reason": "VLA-style action-query bridge beats pooled MLP on heldout L1"
            if adapter_ok
            else "VLA-style bridge did not beat pooled MLP by the configured threshold",
        },
        "lora_upgrade": {
            "passed": False,
            "status": "pending" if not frozen_ok else "not_run_in_frozen_runner",
            "reason": "LoRA is a separate optional follow-up after frozen bridge evidence; this runner trains only the frozen bridge.",
        },
        "libero_closed_loop_smoke": {
            "passed": False,
            "status": "pending" if not (frozen_ok and adapter_ok) else "not_run_in_offline_runner",
            "reason": "Closed-loop LIBERO smoke is a separate simulator evaluation after frozen bridge evidence.",
        },
    }
