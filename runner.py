"""Frozen-Wan offline runner for the VLA-Adapter bridge."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .action_heads import load_vla_action_head_cls
from .artifacts import checkpoint_rows, write_architecture, write_config_snapshot, write_environment, write_manifests, write_reports, write_repo_snapshot
from .constants import VLA_ACTION_DIM, VLA_NUM_ACTIONS_CHUNK, VLA_NUM_ACTION_TOKENS
from .datasets import load_training_samples, prepare_features, stack_targets
from .metrics import decide_acceptance, metric_rows
from .training import action_mean_runtime, train_variant, zero_runtime
from .types import PolicyRuntime
from .utils import read_json, write_csv, write_json

def run_frozen_bridge_training(config_path: Path, output: Path, command: str) -> int:
    start_total = time.time()
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(config_path)
    torch.set_num_threads(int(config.get("torch_num_threads", 8)))

    write_config_snapshot(output, config_path, config)
    write_environment(output, config)
    write_repo_snapshot(output)
    (output / "commands.txt").write_text(command + "\n")

    device = torch.device(str(config["device"]))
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
    num_task_tokens = total_task_tokens // source_state_count
    config["num_task_tokens_resolved"] = num_task_tokens
    config["source_state_count_resolved"] = source_state_count
    config["layered_wan_states_resolved"] = layered_wan_states
    targets, masks = stack_targets(samples, VLA_NUM_ACTIONS_CHUNK)
    write_manifests(output, samples, split, features)

    action_head_cls = load_vla_action_head_cls(Path(config["vla_adapter_root"]))
    runtimes: list[PolicyRuntime] = [zero_runtime(targets), action_mean_runtime(targets, masks, split)]
    train_start = time.time()
    for offset, variant in enumerate(config["adapter"]["variants"]):
        runtimes.append(
            train_variant(
                variant=str(variant),
                tokens=features["tokens"],
                pooled=features["pooled"],
                proprio=features["proprio"],
                targets=targets,
                masks=masks,
                split=split,
                config=config,
                action_head_cls=action_head_cls,
                device=device,
                seed_offset=100 * (offset + 1),
            )
        )
    timing_rows.append(
        {
            "stage": "model1_frozen_bridge_training",
            "wall_seconds": time.time() - train_start,
            "peak_gpu_mem_mib": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if torch.cuda.is_available() and device.type == "cuda" else 0.0,
            "samples": len(split.train_idx),
        }
    )

    metrics = metric_rows(runtimes, targets, masks, split)
    acceptance_results = decide_acceptance(metrics, runtimes, config, feature_ok=True)
    checkpoints = checkpoint_rows(output, runtimes)
    curves = [row for runtime in runtimes for row in runtime.curves]
    training_mode = str(config.get("training_mode", "warmup_subset"))
    if training_mode == "full_train":
        train_checks = [acceptance_results["interface_smoke"], acceptance_results["full_train_completion"]]
        primary = "full_train_completed" if all(check.get("passed") for check in train_checks) else "full_train_incomplete"
        blocking_check = next((name for name in ["interface_smoke", "full_train_completion"] if not acceptance_results[name].get("passed")), "")
        next_step = "Run model1 closed-loop/full-horizon LIBERO evaluation before any robot-transfer claim."
    else:
        primary = "all_acceptance_checks_passed" if all(check.get("passed") for check in acceptance_results.values()) else "acceptance_checks_not_met"
        blocking_check = next((name for name, check in acceptance_results.items() if not check.get("passed")), "")
        next_step = "Optionally run LoRA or closed-loop smoke after reviewing frozen bridge evidence."
        if primary == "all_acceptance_checks_passed":
            next_step = "Review artifacts and promote the model1 frozen bridge checkpoint."

    summary = {
        "method": "model1_wan_vla_adapter_frozen_bridge",
        "primary_decision": primary,
        "blocking_check": blocking_check,
        "isolated_from_prior_experiments": True,
        "training_mode": str(config.get("training_mode", "warmup_subset")),
        "dataset_scope": str(config.get("dataset_scope", "unspecified")),
        "sample_count_config": config.get("sample_count", "all"),
        "evidence_scope": "real_wan_tokens_offline_action_prediction_no_simulator",
        "vla_adapter_reference": str(Path(config["vla_adapter_root"]) / "prismatic" / "models" / "action_heads.py"),
        "policy_output_contract": f"FloatTensor[B,{VLA_NUM_ACTIONS_CHUNK},{VLA_ACTION_DIM}] normalized LIBERO actions",
        "wrapper_output_contract": f"FloatTensor[B,{config['adapter']['vla_layers']},{num_task_tokens + VLA_NUM_ACTION_TOKENS},{config['adapter']['hidden_dim']}]",
        "wan_feature_contract": token_meta,
        "split": split_info,
        "acceptance_results": acceptance_results,
        "next_step": next_step,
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
    write_architecture(output, config, token_meta, runtimes)
    write_reports(output, summary)
    successful_primary = {"all_acceptance_checks_passed", "full_train_completed"}
    return 0 if primary in successful_primary else 2


def run_frozen_bridge_cli(config_path: Path, output: Path, command: str) -> int:
    try:
        return run_frozen_bridge_training(config_path, output, command)
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        summary = {
            "method": "model1_wan_vla_adapter_frozen_bridge",
            "primary_decision": "runtime_blocked",
            "isolated_from_prior_experiments": True,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "next_step": "Fix runtime/data/GPU issue, then rerun this model1 frozen bridge command.",
        }
        write_json(output / "model1_summary.json", summary)
        (output / "failure_analysis.md").write_text(
            f"# model1 Runtime Blocker\n\n- Error type: `{type(exc).__name__}`\n- Error: `{exc}`\n\nThis run is isolated from historical experiment labels.\n"
        )
        return 1
