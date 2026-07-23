"""Validated launcher for the model3-derived full B2 backend plugin."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Model4Config, load_config
from .contracts import validate_contract


def build_backend_environment(config: Model4Config, backend_output: Path, run_id: str) -> dict[str, str]:
    training = config.training
    data = config.data
    architecture = config.architecture
    loss = config.loss
    initialization = config.initialization
    checkpointing = training.gradient_checkpointing
    return {
        "DIFFSYNTH_MODEL_BASE_PATH": str(config.backend.checkpoint_root),
        "DIFFSYNTH_SKIP_DOWNLOAD": "true",
        "HF_DATASETS_CACHE": str(config.backend.hf_datasets_cache),
        "PIP_CONFIG_FILE": "/dev/null",
        "GPU_IDS": ",".join(str(value) for value in training.gpu_ids),
        "NUM_PROCESSES": str(training.num_processes),
        "MAIN_PROCESS_PORT": str(training.main_process_port),
        "BATCH_SIZE": str(training.batch_size),
        "GRAD_ACC": str(training.gradient_accumulation_steps),
        "NUM_WORKERS": str(training.num_workers),
        "EVAL_EVERY": "0",
        "MAX_STEPS": str(training.max_steps),
        "SAVE_EVERY": str(training.save_every),
        "WARMUP_STEPS": str(training.warmup_steps),
        "NUM_EPOCHS": str(training.num_epochs),
        "LOG_EVERY": "1",
        "LEARNING_RATE": str(training.learning_rate),
        "LR_SCHEDULER_TYPE": training.lr_scheduler_type,
        "RUN_ID": run_id,
        "RUN_TAG": "model4_libero_spatial",
        "OUTPUT_DIR": str(backend_output),
        "WANDB_PROJECT": "i003-model4",
        "WANDB_NAME": f"model4_spatial_{run_id}",
        "WANDB_MODE": training.wandb_mode,
        "DATASET_DIR": str(data.dataset_dir),
        "LATENT_CACHE_DIR": str(data.latent_cache_dir),
        "TEXT_EMBED_CACHE_DIR": str(data.text_embedding_cache_dir),
        "PRETRAINED_NORM_STATS_PATH": str(data.pretrained_norm_stats),
        "PRETRAINED_NORM_STATS_SHA256": data.pretrained_norm_stats_sha256,
        "FASTWAM_STRICT_DATASET_ERRORS": "true",
        "TEMPORAL_PREFIX_STEPS": str(data.policy_action_horizon),
        "MODEL4_POLICY_ACTION_HORIZON": str(data.policy_action_horizon),
        "NUM_FRAMES": str(data.num_frames),
        "ACTION_VIDEO_FREQ_RATIO": str(data.action_video_freq_ratio),
        "MODEL3_WARMSTART_PATH": str(initialization.model3_checkpoint),
        "MODEL3_WARMSTART_SHA256": initialization.model3_checkpoint_sha256,
        "USE_GRADIENT_CHECKPOINTING": "false",
        "LONG_VIDEO_GRADIENT_CHECKPOINTING": str(checkpointing.long_video).lower(),
        "SHORT_DYNAMICS_GRADIENT_CHECKPOINTING": str(
            checkpointing.short_dynamics
        ).lower(),
        "OBSERVATION_GRADIENT_CHECKPOINTING": str(
            checkpointing.observation
        ).lower(),
        "ACTION_DIT_GRADIENT_CHECKPOINTING": str(checkpointing.action_dit).lower(),
        "LONG_LATENT_FRAMES": str(architecture.long_latent_frames),
        "SHORT_LATENT_FRAMES": str(architecture.short_latent_frames),
        "SHORT_VIDEO_FRAMES": str(data.policy_action_horizon + 1),
        "LONG_ACTION_HORIZON": str(architecture.long_action_horizon),
        "ACTIONS_PER_LATENT_TRANSITION": str(
            architecture.actions_per_latent_transition
        ),
        "CANDIDATE_COUNT": str(architecture.candidate_count),
        "CANDIDATE_MICROBATCH": str(architecture.candidate_microbatch),
        "ACTION_INFERENCE_STEPS": str(architecture.action_inference_steps),
        "VIDEO_INFERENCE_STEPS": str(architecture.video_inference_steps),
        "OUTCOME_HORIZON": str(data.policy_action_horizon),
        "NEGATIVE_ACTION_OFFSET": "0.25",
        "LAMBDA_LONG_VIDEO": str(loss.lambda_long_video),
        "LAMBDA_DYNAMICS": str(loss.lambda_dynamics),
        "LAMBDA_ACTION": str(loss.lambda_action),
        "LAMBDA_PROGRESS": str(loss.lambda_progress),
        "LAMBDA_TERMINAL": str(loss.lambda_terminal),
        "LAMBDA_RANK": str(loss.lambda_rank),
        "RANK_MARGIN": str(loss.rank_margin),
        "TERMINAL_POSITIVE_WEIGHT": str(loss.terminal_positive_weight),
        "VIDEO_SIZE": "[224,448]",
        "NUM_OUTPUT_CAMERAS": "2",
    }


def build_backend_command(config: Model4Config) -> list[str]:
    return [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        config.backend.conda_env,
        "bash",
        str(config.backend.train_script),
        f"model={config.backend.hydra_model}",
        "train_visualization.enabled=false",
    ]


def _git_output(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _run_and_tee(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("Model4 launcher failed to capture the backend output stream.")
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return int(process.wait())


def _prepare_run(
    config: Model4Config,
    config_path: Path,
    run_id: str,
    contract: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    evidence_dir = config.evidence_root / run_id
    backend_output = config.backend_runs_root / run_id
    evidence_dir.mkdir(parents=True, exist_ok=False)
    backend_output.parent.mkdir(parents=True, exist_ok=True)

    _write_json(evidence_dir / "contract_validation.json", contract)
    (evidence_dir / "config_snapshot.json").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    commit = _git_output(config.project_root, "rev-parse", "HEAD")
    dirty = _git_output(config.project_root, "status", "--short")
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "track_id": "model4",
        "run_type": "formal_training",
        "dataset": "LIBERO",
        "suites": ["libero_spatial"],
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "repo_commit": commit,
        "repo_dirty": bool(dirty),
        "environment_name": config.backend.conda_env,
        "primary_decision": "training_active",
        "evidence_scope": "local_training_eval",
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "completed_at": None,
        "backend": "vendored_light_wam",
        "method_lineage": "model3_plus_full_b2_action_conditioned_planning",
        "expected_model_class": "Model4WAM",
        "expected_action_policy_class": "Model4VLAQueryDiTActionExpert",
        "expected_method_id": "model4_full_b2_action_conditioned_planner_v1",
        "backend_role": "vendored_clean_light_wam_infrastructure",
        "backend_output": str(backend_output),
        "model3_warmstart_path": str(config.initialization.model3_checkpoint),
        "model3_warmstart_sha256": config.initialization.model3_checkpoint_sha256,
        "action_conditioned_video_dit": config.architecture.action_conditioned_video_dit,
        "candidate_count": config.architecture.candidate_count,
        "candidate_video_steps": config.architecture.video_inference_steps,
        "trainer_eval_every": 0,
        "batch_size_per_process": config.training.batch_size,
        "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
        "effective_global_batch_size": (
            config.training.batch_size
            * config.training.gradient_accumulation_steps
            * config.training.num_processes
        ),
        "gradient_checkpointing_profile": {
            "long_video": config.training.gradient_checkpointing.long_video,
            "short_dynamics": config.training.gradient_checkpointing.short_dynamics,
            "observation": config.training.gradient_checkpointing.observation,
            "action_dit": config.training.gradient_checkpointing.action_dit,
        },
        "training_log": str(evidence_dir / "logs" / "formal_training.log"),
    }
    _write_json(evidence_dir / "run_manifest.json", manifest)
    (evidence_dir / "repo_snapshot.md").write_text(
        f"# Repository Snapshot\n\n- commit: `{commit}`\n- dirty: `{bool(dirty)}`\n\n```text\n{dirty}\n```\n",
        encoding="utf-8",
    )
    (evidence_dir / "environment.md").write_text(
        "# Environment\n\n"
        f"- host: `{socket.gethostname()}`\n"
        f"- launcher_python: `{sys.version.split()[0]}`\n"
        f"- conda_env: `{config.backend.conda_env}`\n"
        f"- backend: `{config.backend.repo}`\n"
        f"- checkpoint_root: `{config.backend.checkpoint_root}`\n"
        f"- hf_datasets_cache: `{config.backend.hf_datasets_cache}`\n"
        f"- dataset: `{config.data.dataset_dir}`\n"
        f"- latent_cache: `{config.data.latent_cache_dir}`\n"
        f"- pretrained_norm_stats: `{config.data.pretrained_norm_stats}`\n"
        f"- pretrained_norm_stats_sha256: `{config.data.pretrained_norm_stats_sha256}`\n"
        f"- action_video_freq_ratio: `{config.data.action_video_freq_ratio}`\n"
        f"- model3_warmstart: `{config.initialization.model3_checkpoint}`\n"
        f"- model3_warmstart_sha256: `{config.initialization.model3_checkpoint_sha256}`\n"
        f"- batch_size_per_process: `{config.training.batch_size}`\n"
        f"- gradient_accumulation_steps: `{config.training.gradient_accumulation_steps}`\n"
        f"- gradient_checkpointing: `{config.training.gradient_checkpointing}`\n",
        encoding="utf-8",
    )
    (evidence_dir / "run_report.md").write_text(
        "# Model4 Spatial Training\n\n"
        "Status: starting.\n\n"
        f"Backend output: `{backend_output}`\n",
        encoding="utf-8",
    )
    return evidence_dir, backend_output, manifest


def launch(config_path: Path, run_id: str, *, dry_run: bool) -> int:
    config = load_config(config_path)
    config.backend.hf_datasets_cache.mkdir(parents=True, exist_ok=True)
    contract = validate_contract(config, check_paths=not dry_run)
    backend_output = config.backend_runs_root / run_id
    env_overrides = build_backend_environment(config, backend_output, run_id)
    command = build_backend_command(config)
    command_text = " ".join(
        [*(f"{key}={shlex.quote(value)}" for key, value in sorted(env_overrides.items())), shlex.join(command)]
    )
    if dry_run:
        print(command_text)
        return 0

    evidence_dir, backend_output, manifest = _prepare_run(
        config,
        config_path,
        run_id,
        contract,
    )
    (evidence_dir / "commands.txt").write_text(command_text + "\n", encoding="utf-8")
    manifest["primary_decision"] = "training_active"
    _write_json(evidence_dir / "run_manifest.json", manifest)
    (evidence_dir / "run_report.md").write_text(
        "# Model4 Spatial Training\n\n"
        "Status: active.\n\n"
        f"Backend output: `{backend_output}`\n",
        encoding="utf-8",
    )

    process_env = os.environ.copy()
    process_env.update(env_overrides)
    return_code = _run_and_tee(
        command,
        cwd=config.backend.repo,
        env=process_env,
        log_path=evidence_dir / "logs" / "formal_training.log",
    )
    manifest["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest["primary_decision"] = "training_completed" if return_code == 0 else "training_failed"
    manifest["return_code"] = return_code
    _write_json(evidence_dir / "run_manifest.json", manifest)
    (evidence_dir / "run_report.md").write_text(
        "# Model4 Spatial Training\n\n"
        f"Status: {'completed' if return_code == 0 else 'failed'}.\n\n"
        f"Return code: `{return_code}`\n\n"
        f"Backend output: `{backend_output}`\n",
        encoding="utf-8",
    )
    return return_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and launch model4 Spatial training.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_id = args.run_id or dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return launch(args.config.resolve(), run_id, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
