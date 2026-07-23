"""Typed model4 configuration with no backend implementation imports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BackendConfig:
    repo: Path
    conda_env: str
    train_script: Path
    hydra_model: str
    checkpoint_root: Path
    hf_datasets_cache: Path


@dataclass(frozen=True)
class InitializationConfig:
    require_model3_warmstart: bool
    model3_checkpoint: Path
    model3_checkpoint_sha256: str


@dataclass(frozen=True)
class DataConfig:
    dataset_dir: Path
    latent_cache_dir: Path
    text_embedding_cache_dir: Path
    pretrained_norm_stats: Path
    pretrained_norm_stats_sha256: str
    camera_keys: tuple[str, ...]
    camera_resolution: tuple[int, int]
    concat_multi_camera: str
    num_frames: int
    action_video_freq_ratio: int
    video_action_horizon: int
    policy_action_horizon: int


@dataclass(frozen=True)
class ArchitectureConfig:
    parent_track: str
    design_lineage: str
    conditioner_type: str
    uses_state_fusion: bool
    video_backbone: str
    freeze_backbone: bool
    use_backbone_lora: bool
    lora_rank: int
    lora_layers: tuple[int, ...]
    hidden_state_layers: tuple[int, ...]
    adapter_layers: tuple[int, ...]
    action_query_count: int
    action_query_hidden_dim: int
    action_query_heads: int
    action_query_bridge_depth: int
    action_decoder: str
    action_dit_layers: int
    action_dit_hidden_dim: int
    future_video_flow_loss: bool
    action_flow_loss: bool
    uses_privileged_future_latent_as_input: bool
    action_conditioned_video_dit: bool
    full_video_dit_candidate_rollout: bool
    outcome_value_head: bool
    long_latent_frames: int
    short_latent_frames: int
    long_action_horizon: int
    actions_per_latent_transition: int
    candidate_count: int
    candidate_microbatch: int
    action_inference_steps: int
    video_inference_steps: int


@dataclass(frozen=True)
class LossConfig:
    lambda_long_video: float
    lambda_dynamics: float
    lambda_action: float
    lambda_progress: float
    lambda_terminal: float
    lambda_rank: float
    rank_margin: float
    terminal_positive_weight: float


@dataclass(frozen=True)
class GradientCheckpointingConfig:
    long_video: bool
    short_dynamics: bool
    observation: bool
    action_dit: bool


@dataclass(frozen=True)
class TrainingConfig:
    gpu_ids: tuple[int, ...]
    num_processes: int
    main_process_port: int
    batch_size: int
    gradient_accumulation_steps: int
    num_workers: int
    max_steps: int
    save_every: int
    warmup_steps: int
    num_epochs: int
    learning_rate: float
    lr_scheduler_type: str
    wandb_mode: str
    gradient_checkpointing: GradientCheckpointingConfig


@dataclass(frozen=True)
class EvaluationConfig:
    suite: str
    tasks: int
    trials_per_task: int
    min_success_rate: float
    num_inference_steps: int
    max_episode_steps: int


@dataclass(frozen=True)
class Model4Config:
    project_root: Path
    track_id: str
    backend: BackendConfig
    initialization: InitializationConfig
    data: DataConfig
    architecture: ArchitectureConfig
    loss: LossConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    evidence_root: Path
    backend_runs_root: Path


def _path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def load_config(path: str | Path) -> Model4Config:
    config_path = Path(path).expanduser().resolve()
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    project_root = _path(config_path.parent, raw["project_root"])
    backend_raw = raw["backend"]
    initialization_raw = raw["initialization"]
    data_raw = raw["data"]
    architecture_raw = raw["architecture"]
    loss_raw = raw["loss"]
    training_raw = raw["training"]
    checkpointing_raw = training_raw["gradient_checkpointing"]
    evaluation_raw = raw["evaluation"]
    backend_repo = _path(project_root, backend_raw["repo"])

    return Model4Config(
        project_root=project_root,
        track_id=str(raw["track_id"]),
        backend=BackendConfig(
            repo=backend_repo,
            conda_env=str(backend_raw["conda_env"]),
            train_script=_path(project_root, backend_raw["train_script"]),
            hydra_model=str(backend_raw["hydra_model"]),
            checkpoint_root=_path(project_root, backend_raw["checkpoint_root"]),
            hf_datasets_cache=_path(project_root, backend_raw["hf_datasets_cache"]),
        ),
        initialization=InitializationConfig(
            require_model3_warmstart=bool(
                initialization_raw["require_model3_warmstart"]
            ),
            model3_checkpoint=_path(
                project_root,
                initialization_raw["model3_checkpoint"],
            ),
            model3_checkpoint_sha256=str(
                initialization_raw["model3_checkpoint_sha256"]
            ).lower(),
        ),
        data=DataConfig(
            dataset_dir=_path(project_root, data_raw["dataset_dir"]),
            latent_cache_dir=_path(project_root, data_raw["latent_cache_dir"]),
            text_embedding_cache_dir=_path(project_root, data_raw["text_embedding_cache_dir"]),
            pretrained_norm_stats=_path(
                project_root,
                data_raw["pretrained_norm_stats"],
            ),
            pretrained_norm_stats_sha256=str(
                data_raw["pretrained_norm_stats_sha256"]
            ).lower(),
            camera_keys=tuple(str(value) for value in data_raw["camera_keys"]),
            camera_resolution=tuple(int(value) for value in data_raw["camera_resolution"]),
            concat_multi_camera=str(data_raw["concat_multi_camera"]),
            num_frames=int(data_raw["num_frames"]),
            action_video_freq_ratio=int(data_raw["action_video_freq_ratio"]),
            video_action_horizon=int(data_raw["video_action_horizon"]),
            policy_action_horizon=int(data_raw["policy_action_horizon"]),
        ),
        architecture=ArchitectureConfig(
            parent_track=str(architecture_raw["parent_track"]),
            design_lineage=str(architecture_raw["design_lineage"]),
            conditioner_type=str(architecture_raw["conditioner_type"]),
            uses_state_fusion=bool(architecture_raw["uses_state_fusion"]),
            video_backbone=str(architecture_raw["video_backbone"]),
            freeze_backbone=bool(architecture_raw["freeze_backbone"]),
            use_backbone_lora=bool(architecture_raw["use_backbone_lora"]),
            lora_rank=int(architecture_raw["lora_rank"]),
            lora_layers=tuple(int(value) for value in architecture_raw["lora_layers"]),
            hidden_state_layers=tuple(int(value) for value in architecture_raw["hidden_state_layers"]),
            adapter_layers=tuple(int(value) for value in architecture_raw["adapter_layers"]),
            action_query_count=int(architecture_raw["action_query_count"]),
            action_query_hidden_dim=int(architecture_raw["action_query_hidden_dim"]),
            action_query_heads=int(architecture_raw["action_query_heads"]),
            action_query_bridge_depth=int(architecture_raw["action_query_bridge_depth"]),
            action_decoder=str(architecture_raw["action_decoder"]),
            action_dit_layers=int(architecture_raw["action_dit_layers"]),
            action_dit_hidden_dim=int(architecture_raw["action_dit_hidden_dim"]),
            future_video_flow_loss=bool(architecture_raw["future_video_flow_loss"]),
            action_flow_loss=bool(architecture_raw["action_flow_loss"]),
            uses_privileged_future_latent_as_input=bool(
                architecture_raw["uses_privileged_future_latent_as_input"]
            ),
            action_conditioned_video_dit=bool(
                architecture_raw["action_conditioned_video_dit"]
            ),
            full_video_dit_candidate_rollout=bool(
                architecture_raw["full_video_dit_candidate_rollout"]
            ),
            outcome_value_head=bool(architecture_raw["outcome_value_head"]),
            long_latent_frames=int(architecture_raw["long_latent_frames"]),
            short_latent_frames=int(architecture_raw["short_latent_frames"]),
            long_action_horizon=int(architecture_raw["long_action_horizon"]),
            actions_per_latent_transition=int(
                architecture_raw["actions_per_latent_transition"]
            ),
            candidate_count=int(architecture_raw["candidate_count"]),
            candidate_microbatch=int(architecture_raw["candidate_microbatch"]),
            action_inference_steps=int(architecture_raw["action_inference_steps"]),
            video_inference_steps=int(architecture_raw["video_inference_steps"]),
        ),
        loss=LossConfig(
            lambda_long_video=float(loss_raw["lambda_long_video"]),
            lambda_dynamics=float(loss_raw["lambda_dynamics"]),
            lambda_action=float(loss_raw["lambda_action"]),
            lambda_progress=float(loss_raw["lambda_progress"]),
            lambda_terminal=float(loss_raw["lambda_terminal"]),
            lambda_rank=float(loss_raw["lambda_rank"]),
            rank_margin=float(loss_raw["rank_margin"]),
            terminal_positive_weight=float(loss_raw["terminal_positive_weight"]),
        ),
        training=TrainingConfig(
            gpu_ids=tuple(int(value) for value in training_raw["gpu_ids"]),
            num_processes=int(training_raw["num_processes"]),
            main_process_port=int(training_raw["main_process_port"]),
            batch_size=int(training_raw["batch_size"]),
            gradient_accumulation_steps=int(training_raw["gradient_accumulation_steps"]),
            num_workers=int(training_raw["num_workers"]),
            max_steps=int(training_raw["max_steps"]),
            save_every=int(training_raw["save_every"]),
            warmup_steps=int(training_raw["warmup_steps"]),
            num_epochs=int(training_raw["num_epochs"]),
            learning_rate=float(training_raw["learning_rate"]),
            lr_scheduler_type=str(training_raw["lr_scheduler_type"]),
            wandb_mode=str(training_raw["wandb_mode"]),
            gradient_checkpointing=GradientCheckpointingConfig(
                long_video=bool(checkpointing_raw["long_video"]),
                short_dynamics=bool(checkpointing_raw["short_dynamics"]),
                observation=bool(checkpointing_raw["observation"]),
                action_dit=bool(checkpointing_raw["action_dit"]),
            ),
        ),
        evaluation=EvaluationConfig(
            suite=str(evaluation_raw["suite"]),
            tasks=int(evaluation_raw["tasks"]),
            trials_per_task=int(evaluation_raw["trials_per_task"]),
            min_success_rate=float(evaluation_raw["min_success_rate"]),
            num_inference_steps=int(evaluation_raw["num_inference_steps"]),
            max_episode_steps=int(evaluation_raw["max_episode_steps"]),
        ),
        evidence_root=_path(project_root, raw["evidence_root"]),
        backend_runs_root=_path(project_root, raw["backend_runs_root"]),
    )
