"""Write run artifacts, manifests, checkpoints, and Markdown reports."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from i003_wam_probe.data import SmokeSample, parse_source

from .constants import REPO_ROOT, VLA_ACTION_DIM, VLA_NUM_ACTIONS_CHUNK
from .types import TrajectorySplit, PolicyRuntime
from .utils import run_cmd, write_csv, write_json

def checkpoint_rows(output: Path, runtimes: list[PolicyRuntime]) -> list[dict[str, Any]]:
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for runtime in runtimes:
        if runtime.model is None:
            continue
        path = checkpoint_dir / f"{runtime.variant}.pt"
        torch.save(
            {
                "variant": runtime.variant,
                "role": runtime.role,
                "state_dict": {key: value.detach().cpu() for key, value in runtime.model.state_dict().items()},
                "best_epoch": runtime.best_epoch,
                "trainable_params": runtime.trainable_params,
            },
            path,
        )
        rows.append(
            {
                "variant": runtime.variant,
                "checkpoint_path": str(path.relative_to(output)),
                "trainable_params": runtime.trainable_params,
                "best_epoch": runtime.best_epoch,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return rows


def write_environment(output: Path, config: dict[str, Any]) -> None:
    lines = [
        "# Environment",
        "",
        f"- Python: `{sys.version.split()[0]}`",
        f"- Platform: `{platform.platform()}`",
        f"- Torch: `{torch.__version__}`",
        f"- CUDA available: `{torch.cuda.is_available()}`",
        f"- CUDA device count: `{torch.cuda.device_count() if torch.cuda.is_available() else 0}`",
        f"- Device: `{config['device']}`",
        f"- Wan model root: `{config['model_root']}`",
        f"- VLA-Adapter root: `{config['vla_adapter_root']}`",
        "",
        "## nvidia-smi",
        "",
        "```text",
        run_cmd(["nvidia-smi"], timeout=20),
        "```",
    ]
    (output / "environment.md").write_text("\n".join(lines) + "\n")


def write_repo_snapshot(output: Path) -> None:
    lines = [
        "# Repo Snapshot",
        "",
        f"- Path: `{REPO_ROOT}`",
        f"- Branch: `{run_cmd(['git', 'branch', '--show-current'])}`",
        f"- HEAD: `{run_cmd(['git', 'rev-parse', 'HEAD'])}`",
        "",
        "```text",
        run_cmd(["git", "status", "--short"]),
        "```",
    ]
    (output / "repo_snapshot.md").write_text("\n".join(lines) + "\n")


def write_config_snapshot(output: Path, config_path: Path, config: dict[str, Any]) -> None:
    snapshot = output / "config_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        shutil.copy2(config_path, snapshot / config_path.name)
    for source, name in [
        (REPO_ROOT / "model1" / "README.md", "model1_README.md"),
        (REPO_ROOT / "CODEX.md", "target_CODEX.md"),
        (REPO_ROOT / "docs" / "agent-workflow.md", "target_agent_workflow.md"),
        (REPO_ROOT / "specs" / "00-project-status.md", "target_project_status.md"),
        (REPO_ROOT / "specs" / "04-interface-contracts.md", "target_interface_contracts.md"),
        (REPO_ROOT / "VLA-Adapter" / ".codojo" / "interface-notes.md", "vla_adapter_interface_notes.md"),
        (REPO_ROOT / "VLA-Adapter" / "prismatic" / "models" / "action_heads.py", "vla_adapter_action_heads.py"),
    ]:
        if source.exists():
            shutil.copy2(source, snapshot / name)
    write_json(snapshot / "resolved_model1_config.json", config)


def write_architecture(output: Path, config: dict[str, Any], token_meta: list[dict[str, Any]], runtimes: list[PolicyRuntime]) -> None:
    action_head_path = Path(config["vla_adapter_root"]) / "prismatic" / "models" / "action_heads.py"
    digest = hashlib.sha256(action_head_path.read_bytes()).hexdigest() if action_head_path.exists() else ""
    trainable = {runtime.variant: runtime.trainable_params for runtime in runtimes}
    lines = [
        "# Model1 Wan-to-VLA Adapter Architecture",
        "",
        "- This is a formal model1 run, isolated from historical experiment runners.",
        f"- VLA-Adapter action head source: `{action_head_path}`",
        f"- VLA-Adapter action head SHA256: `{digest}`",
        "- Exact action-head entrypoint used: `L1RegressionActionHead.predict_action()`.",
        f"- Wrapper output contract: `[B, {config['adapter']['vla_layers']}, Video_T + 64, {config['adapter']['hidden_dim']}]`.",
        f"- Resolved `Video_T`: `{config['num_task_tokens_resolved']}`.",
        f"- Layered Wan states: `{config.get('layered_wan_states_resolved', False)}`.",
        f"- Source state count: `{config.get('source_state_count_resolved', 1)}`.",
        f"- Policy output: `[B, {VLA_NUM_ACTIONS_CHUNK}, {VLA_ACTION_DIM}]` normalized LIBERO actions.",
        f"- Dataset scope: `{config.get('dataset_scope', 'unspecified')}`",
        f"- Training mode: `{config.get('training_mode', 'warmup_subset')}`",
        f"- Sample count config: `{config.get('sample_count', 'all')}`",
        f"- Wan token contract: `{json.dumps(token_meta)}`",
        f"- Trainable parameter counts: `{json.dumps(trainable, sort_keys=True)}`",
        "- Frozen Video-DiT status: Wan2.1 is used only for no-grad token extraction in the frozen runner.",
        "- LoRA status: optional follow-up after the frozen bridge baseline.",
    ]
    (output / "adapter_architecture.md").write_text("\n".join(lines) + "\n")


def write_manifests(output: Path, samples: list[SmokeSample], split: TrajectorySplit, features: dict[str, torch.Tensor]) -> None:
    split_lookup = {idx: "train" for idx in split.train_idx}
    split_lookup.update({idx: "dev" for idx in split.dev_idx})
    split_lookup.update({idx: "test" for idx in split.test_idx})
    rows = []
    token_features = features.get("raw_tokens", features["tokens"])
    for idx, sample in enumerate(samples):
        parsed = parse_source(sample.source)
        wan_finite = bool(torch.isfinite(token_features[idx]).all().item())
        proprio_finite = bool(torch.isfinite(features["raw_proprio"][idx]).all().item())
        rows.append(
            {
                "sample_id": sample.sample_id,
                "suite": sample.suite,
                "task": parsed["task"],
                "episode_group": parsed["episode"],
                "split": split_lookup[idx],
                "source": sample.source,
                "has_video_latent": True,
                "has_wan_tokens": wan_finite,
                "has_proprio": proprio_finite,
                "has_action_target": True,
                "finite": bool(wan_finite and proprio_finite and torch.isfinite(sample.actions).all().item()),
            }
        )
    write_csv(
        output / "trajectory_window_manifest.csv",
        rows,
        ["sample_id", "suite", "task", "episode_group", "split", "source", "has_video_latent", "has_wan_tokens", "has_proprio", "has_action_target", "finite"],
    )


def write_reports(output: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Model1 Run Report",
        "",
        f"- Primary decision: `{summary['primary_decision']}`",
        f"- Evidence scope: `{summary['evidence_scope']}`",
        f"- Isolated from prior experiments: `{summary['isolated_from_prior_experiments']}`",
        "",
        "## Acceptance Checks",
        "",
    ]
    for check_name, check in summary["acceptance_results"].items():
        lines.append(f"- `{check_name}`: passed=`{check.get('passed')}`, status=`{check.get('status', '')}`, reason={check.get('reason')}")
    lines.extend(["", "## Next", "", summary["next_step"]])
    (output / "run_report.md").write_text("\n".join(lines) + "\n")
    successful_primary = {"all_acceptance_checks_passed", "full_train_completed"}
    if summary["primary_decision"] not in successful_primary:
        (output / "failure_analysis.md").write_text(
            "\n".join(
                [
                    "# Model1 Failure Analysis",
                    "",
                    f"- Primary decision: `{summary['primary_decision']}`",
                    f"- Blocking check: `{summary.get('blocking_check', '')}`",
                    f"- Next step: {summary['next_step']}",
                    "",
                    "This run is isolated from historical experiment labels.",
                ]
            )
            + "\n"
        )

def lora_checkpoint_rows(output: Path, policy: nn.Module, dit: nn.Module, lora_manifest: list[dict[str, Any]], best_epoch: int) -> list[dict[str, Any]]:
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "vla_adapter_bridge_lora_upgrade.pt"
    lora_state = {name: value.detach().cpu() for name, value in dit.state_dict().items() if "down.weight" in name or "up.weight" in name}
    torch.save(
        {
            "variant": "vla_adapter_lora_upgrade",
            "policy_state_dict": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
            "wan_lora_state_dict": lora_state,
            "lora_manifest": lora_manifest,
            "best_epoch": int(best_epoch),
        },
        path,
    )
    return [
        {
            "variant": "vla_adapter_lora_upgrade",
            "checkpoint_path": str(path.relative_to(output)),
            "trainable_params": int(
                sum(param.numel() for param in policy.parameters() if param.requires_grad)
                + sum(param.numel() for param in dit.parameters() if param.requires_grad)
            ),
            "best_epoch": int(best_epoch),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    ]
