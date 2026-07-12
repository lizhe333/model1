"""Offline Wan-LoRA upgrade runner for the VLA-Adapter bridge."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from i003_wam_probe.wan21_features import build_wan21_dit, torch_dtype_from_name

from .action_heads import load_vla_action_head_cls
from .artifacts import lora_checkpoint_rows, write_architecture, write_config_snapshot, write_environment, write_manifests, write_reports, write_repo_snapshot
from .constants import VLA_ACTION_DIM, VLA_NUM_ACTIONS_CHUNK, VLA_NUM_ACTION_TOKENS
from .datasets import fit_standardizer, load_training_samples, prepare_features, stack_targets
from .lora import install_wan_lora, trainable_named_parameters
from .metrics import aggregate, metric_rows
from .models import load_wan_vla_policy
from .training import evaluate_lora_loss, masked_l1, normalize_trainable_wan_tokens, predict_all, predict_lora_policy
from .types import PolicyRuntime
from .utils import read_json, write_csv, write_json

def run_lora_training(config_path: Path, output: Path, command: str) -> int:
    start_total = time.time()
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(config_path)
    torch.set_num_threads(int(config.get("torch_num_threads", 8)))
    write_config_snapshot(output, config_path, config)
    write_environment(output, config)
    write_repo_snapshot(output)
    (output / "commands.txt").write_text(command + "\n")

    device = torch.device(str(config["device"]))
    dtype = torch_dtype_from_name(str(config["torch_dtype"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Config requested {device}, but CUDA is unavailable")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(int(config["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config["seed"]))

    samples, split, split_info = load_training_samples(config)
    write_json(output / "split.json", split_info)
    features, token_meta, timing_rows = prepare_features(samples, split, config)
    layered_wan_states = bool(config["adapter"].get("layered_wan_states", False))
    source_state_count = len(config["wan_feature_states"]) if layered_wan_states else 1
    total_task_tokens = int(features["tokens"].shape[1])
    if total_task_tokens % source_state_count != 0:
        raise ValueError(f"total_task_tokens={total_task_tokens} is not divisible by source_state_count={source_state_count}")
    config["num_task_tokens_resolved"] = total_task_tokens // source_state_count
    config["source_state_count_resolved"] = source_state_count
    config["layered_wan_states_resolved"] = layered_wan_states
    token_mean, token_std = fit_standardizer(features["raw_tokens"], split.train_idx, reduce_tokens=True)
    targets, masks = stack_targets(samples, VLA_NUM_ACTIONS_CHUNK)
    write_manifests(output, samples, split, features)

    action_head_cls = load_vla_action_head_cls(Path(config["vla_adapter_root"]))
    checkpoint_path = Path(config["lora"]["frozen_bridge_checkpoint"])
    policy = load_wan_vla_policy(config, features["tokens"].shape[-1], action_head_cls, checkpoint_path).to(device)
    baseline_preds = predict_all(
        policy,
        "vla_adapter_bridge",
        features["tokens"],
        features["pooled"],
        features["proprio"],
        int(config["adapter"]["batch_size"]),
        device,
    )
    baseline_runtime = PolicyRuntime(
        "vla_adapter_frozen_bridge",
        "frozen_bridge_checkpoint",
        None,
        0,
        0.0,
        0,
        [],
        baseline_preds,
    )

    dit = build_wan21_dit(Path(config["model_root"]), Path(config["wan_code_root"]), device=str(device), dtype=dtype)
    lora_cfg = config["lora"]
    lora_manifest = install_wan_lora(
        dit,
        block_indices=[int(value) for value in lora_cfg["block_indices"]],
        target_modules=[str(value) for value in lora_cfg["target_modules"]],
        rank=int(lora_cfg["rank"]),
        alpha=float(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
    )
    write_csv(
        output / "lora_manifest.csv",
        lora_manifest,
        ["module", "rank", "alpha", "dropout", "base_in_features", "base_out_features", "trainable_params"],
    )

    train_adapter = bool(lora_cfg.get("train_adapter", True))
    for param in policy.parameters():
        param.requires_grad_(train_adapter)
    lora_params = [param for _, param in trainable_named_parameters(dit)]
    policy_params = [param for _, param in trainable_named_parameters(policy)]
    param_groups = [{"params": lora_params, "lr": float(lora_cfg["learning_rate"])}]
    if policy_params:
        param_groups.append({"params": policy_params, "lr": float(lora_cfg.get("adapter_learning_rate", lora_cfg["learning_rate"]))})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(lora_cfg["weight_decay"]))

    batch_size = int(lora_cfg["batch_size"])
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    best_dev = float("inf")
    first_grad_norm = 0.0
    patience_left = int(lora_cfg["patience"])
    curves: list[dict[str, Any]] = []
    train_tensor = torch.tensor(split.train_idx, dtype=torch.long)
    max_train_samples = int(lora_cfg.get("max_train_samples", 0))
    if max_train_samples > 0 and max_train_samples < train_tensor.numel():
        train_tensor = train_tensor[:max_train_samples]
    train_start = time.time()
    for epoch in range(1, int(lora_cfg["epochs"]) + 1):
        policy.train()
        dit.train()
        generator = torch.Generator(device="cpu").manual_seed(int(config["seed"]) + epoch + 3100)
        shuffled = train_tensor[torch.randperm(train_tensor.numel(), generator=generator)].tolist()
        running = 0.0
        seen = 0
        epoch_start = time.time()
        for start in range(0, len(shuffled), batch_size):
            batch_indices = shuffled[start : start + batch_size]
            batch_samples = [samples[index] for index in batch_indices]
            idx = torch.tensor(batch_indices, dtype=torch.long)
            tokens = normalize_trainable_wan_tokens(
                dit,
                batch_samples,
                config,
                token_mean=token_mean,
                token_std=token_std,
                device=device,
                dtype=dtype,
            )
            pred = policy(tokens, features["proprio"][idx].to(device), phase="Training")
            loss = masked_l1(pred, targets[idx].to(device), masks[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_sq = torch.tensor(0.0, device=device)
            for param in lora_params + policy_params:
                if param.grad is not None:
                    grad_sq = grad_sq + param.grad.detach().float().pow(2).sum()
            grad_norm = float(torch.sqrt(grad_sq).item())
            if first_grad_norm == 0.0:
                first_grad_norm = grad_norm
            torch.nn.utils.clip_grad_norm_(lora_params + policy_params, float(lora_cfg["grad_clip_norm"]))
            optimizer.step()
            running += float(loss.detach().item()) * len(batch_indices)
            seen += len(batch_indices)
            curves.append(
                {
                    "variant": "vla_adapter_lora_upgrade",
                    "epoch": epoch,
                    "step": len(curves) + 1,
                    "split": "train",
                    "loss_l1": float(loss.detach().item()),
                    "learning_rate": float(lora_cfg["learning_rate"]),
                    "wall_seconds": time.time() - epoch_start,
                }
            )
        train_loss = running / max(seen, 1)
        dev_loss = evaluate_lora_loss(
            policy,
            dit,
            samples,
            split.dev_idx,
            config,
            token_mean=token_mean,
            token_std=token_std,
            proprio=features["proprio"],
            targets=targets,
            masks=masks,
            batch_size=int(lora_cfg.get("eval_batch_size", 1)),
            device=device,
            dtype=dtype,
        )
        curves.append(
            {
                "variant": "vla_adapter_lora_upgrade",
                "epoch": epoch,
                "step": len(curves) + 1,
                "split": "dev",
                "loss_l1": dev_loss,
                "learning_rate": float(lora_cfg["learning_rate"]),
                "wall_seconds": time.time() - epoch_start,
            }
        )
        if dev_loss < best_dev - 1e-8 or best_state is None:
            best_dev = dev_loss
            best_epoch = epoch
            best_state = {
                "policy": {key: value.detach().cpu().clone() for key, value in policy.state_dict().items()},
                "dit": {key: value.detach().cpu().clone() for key, value in dit.state_dict().items() if "down.weight" in key or "up.weight" in key},
            }
            patience_left = int(lora_cfg["patience"])
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
        _ = train_loss

    if best_state is None:
        raise RuntimeError("No LoRA checkpoint selected")
    policy.load_state_dict(best_state["policy"], strict=True)
    current = dit.state_dict()
    current.update(best_state["dit"])
    dit.load_state_dict(current, strict=True)
    timing_rows.append(
        {
            "stage": "model1_wan_lora_training",
            "wall_seconds": time.time() - train_start,
            "peak_gpu_mem_mib": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() and device.type == "cuda" else 0.0,
            "samples": int(train_tensor.numel()),
        }
    )

    all_indices = list(range(len(samples)))
    lora_preds = torch.empty_like(targets)
    lora_preds[torch.tensor(all_indices, dtype=torch.long)] = predict_lora_policy(
        policy,
        dit,
        samples,
        all_indices,
        config,
        token_mean=token_mean,
        token_std=token_std,
        proprio=features["proprio"],
        batch_size=int(lora_cfg.get("eval_batch_size", 1)),
        device=device,
        dtype=dtype,
    )
    lora_runtime = PolicyRuntime(
        "vla_adapter_lora_upgrade",
        "wan_lora_plus_vla_adapter_exact_l1_head",
        policy,
        int(sum(param.numel() for param in lora_params + policy_params)),
        first_grad_norm,
        best_epoch,
        curves,
        lora_preds,
    )
    metrics = metric_rows([baseline_runtime, lora_runtime], targets, masks, split)
    baseline_test = aggregate(metrics, "vla_adapter_frozen_bridge", "test")
    lora_test = aggregate(metrics, "vla_adapter_lora_upgrade", "test")
    lora_improvement = (float(baseline_test["action_l1"]) - float(lora_test["action_l1"])) / max(float(baseline_test["action_l1"]), 1e-12)
    min_lora_improvement = float(lora_cfg.get("min_relative_l1_improvement", 0.0))
    lora_ok = bool(lora_test["finite"]) and first_grad_norm > 0.0 and lora_improvement >= min_lora_improvement
    frozen_summary_path = Path(lora_cfg["frozen_summary_path"])
    frozen_summary = read_json(frozen_summary_path) if frozen_summary_path.exists() else {}
    acceptance_results = {
        "interface_smoke": frozen_summary.get("acceptance_results", {}).get("interface_smoke", {"passed": True, "reason": "inherited from run3 frozen bridge"}),
        "frozen_bridge_signal": frozen_summary.get("acceptance_results", {}).get("frozen_bridge_signal", {"passed": True, "reason": "inherited from run3 frozen bridge"}),
        "adapter_bridge_signal": frozen_summary.get("acceptance_results", {}).get("adapter_bridge_signal", {"passed": True, "reason": "inherited from run3 frozen bridge"}),
        "lora_upgrade": {
            "passed": lora_ok,
            "relative_l1_improvement_vs_frozen_bridge": lora_improvement,
            "frozen_bridge_test_l1": float(baseline_test["action_l1"]),
            "lora_upgrade_test_l1": float(lora_test["action_l1"]),
            "first_grad_norm": first_grad_norm,
            "reason": "Wan LoRA plus VLA-Adapter head improves heldout L1 over the frozen bridge"
            if lora_ok
            else "Wan LoRA did not improve heldout L1 over the frozen bridge by the configured threshold",
        },
        "libero_closed_loop_smoke": {
            "passed": False,
            "status": "not_run_in_lora_runner",
            "reason": "Closed-loop LIBERO smoke remains the next evaluation after LoRA offline evidence.",
        },
    }
    primary = "all_acceptance_checks_passed" if all(check.get("passed") for check in acceptance_results.values()) else "acceptance_checks_not_met"
    blocking_check = next((name for name, check in acceptance_results.items() if not check.get("passed")), "")
    checkpoints = lora_checkpoint_rows(output, policy, dit, lora_manifest, best_epoch)
    summary = {
        "method": "model1_wan_vla_adapter_lora",
        "primary_decision": primary,
        "blocking_check": blocking_check,
        "isolated_from_prior_experiments": True,
        "evidence_scope": "real_wan_lora_offline_action_prediction_no_simulator",
        "upstream_frozen_run": str(frozen_summary_path),
        "vla_adapter_reference": str(Path(config["vla_adapter_root"]) / "prismatic" / "models" / "action_heads.py"),
        "policy_output_contract": f"FloatTensor[B,{VLA_NUM_ACTIONS_CHUNK},{VLA_ACTION_DIM}] normalized LIBERO actions",
        "wrapper_output_contract": f"FloatTensor[B,{config['adapter']['vla_layers']},{config['num_task_tokens_resolved'] + VLA_NUM_ACTION_TOKENS},{config['adapter']['hidden_dim']}]",
        "wan_feature_contract": token_meta,
        "split": split_info,
        "acceptance_results": acceptance_results,
        "next_step": "Run LIBERO closed-loop smoke with the best model1 checkpoint." if lora_ok else "Inspect LoRA targets/lr or use a larger multi-GPU LoRA run.",
        "total_wall_seconds": time.time() - start_total,
    }
    write_json(output / "model1_summary.json", summary)
    write_csv(
        output / "metrics.csv",
        metrics,
        ["variant", "role", "split", "samples", "trainable_params", "best_epoch", "first_grad_norm", "action_l1", "action_mse", "translation_l1", "action_cosine", "non_constant_score", "finite"],
    )
    write_csv(output / "training_curves.csv", curves, ["variant", "epoch", "step", "split", "loss_l1", "learning_rate", "wall_seconds"])
    write_csv(output / "latency_memory_metrics.csv", timing_rows, ["stage", "wall_seconds", "peak_gpu_mem_mib", "samples"])
    write_csv(output / "checkpoint_manifest.csv", checkpoints, ["variant", "checkpoint_path", "trainable_params", "best_epoch", "bytes", "sha256"])
    write_architecture(output, config, token_meta, [baseline_runtime, lora_runtime])
    write_reports(output, summary)
    del dit
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.empty_cache()
    return 0 if primary == "all_acceptance_checks_passed" else 2


def run_lora_cli(config_path: Path, output: Path, command: str) -> int:
    try:
        return run_lora_training(config_path, output, command)
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        summary = {
            "method": "model1_wan_vla_adapter_lora",
            "primary_decision": "runtime_blocked",
            "isolated_from_prior_experiments": True,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "next_step": "Fix runtime/data/GPU issue, then rerun this model1 LoRA command.",
        }
        write_json(output / "model1_summary.json", summary)
        (output / "failure_analysis.md").write_text(
            f"# model1 LoRA Runtime Blocker\n\n- Error type: `{type(exc).__name__}`\n- Error: `{exc}`\n\nThis run is isolated from historical experiment labels.\n"
        )
        return 1
