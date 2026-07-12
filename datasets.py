"""Load LIBERO windows and convert Wan activations into train-ready tensors."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn

from i003_wam_probe.data import SmokeSample, load_smoke_samples, parse_source, sample_group
from i003_wam_probe.wan21_features import (
    _prepare_tokens,
    build_wan21_dit,
    extract_wan_token_features,
    import_fastwam_wan,
    torch_dtype_from_name,
)

from .types import TrajectorySplit

FULL_SAMPLE_COUNT_VALUES = {"all", "full", "full_dataset"}


def sample_count_is_full(value: Any) -> bool:
    return isinstance(value, str) and value.lower() in FULL_SAMPLE_COUNT_VALUES


def configured_data_roots(config: dict[str, Any]) -> list[Path]:
    if "data_roots" in config:
        roots = [Path(value) for value in config["data_roots"]]
    else:
        roots = [Path(config["data_root"])]
    if not roots:
        raise ValueError("model1 requires at least one data root")
    return roots


def load_sample_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return [str(value) for value in payload]
    if isinstance(payload, dict) and "sample_ids" in payload:
        return [str(value) for value in payload["sample_ids"]]
    raise ValueError(f"Unsupported sample id manifest format: {path}")


def select_evenly_spaced(items: list[Any], count: int) -> list[Any]:
    if count >= len(items):
        return list(items)
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    indices = [round(i * (len(items) - 1) / (count - 1)) for i in range(count)]
    selected: list[Any] = []
    seen: set[int] = set()
    for index in indices:
        if index not in seen:
            selected.append(items[index])
            seen.add(index)
    if len(selected) != count:
        raise RuntimeError("evenly spaced selection produced duplicate indices")
    return selected


def make_split(samples: list[SmokeSample], config: dict[str, Any]) -> TrajectorySplit:
    group_order: list[str] = []
    group_to_indices: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        group = sample_group(sample, str(config["split_group_key"]))
        if group not in group_to_indices:
            group_order.append(group)
            group_to_indices[group] = []
        group_to_indices[group].append(index)
    if len(group_order) < 3:
        raise ValueError(f"Need at least 3 groups for model1 split, got {len(group_order)}")
    dev_mod = int(config["dev_group_modulo"])
    dev_rem = int(config["dev_group_remainder"])
    test_mod = int(config["test_group_modulo"])
    test_rem = int(config["test_group_remainder"])
    train_groups: list[str] = []
    dev_groups: list[str] = []
    test_groups: list[str] = []
    for group_index, group in enumerate(group_order):
        if group_index % test_mod == test_rem:
            test_groups.append(group)
        elif group_index % dev_mod == dev_rem:
            dev_groups.append(group)
        else:
            train_groups.append(group)
    train_idx = sorted(index for group in train_groups for index in group_to_indices[group])
    dev_idx = sorted(index for group in dev_groups for index in group_to_indices[group])
    test_idx = sorted(index for group in test_groups for index in group_to_indices[group])
    if not train_idx or not dev_idx or not test_idx:
        raise ValueError("model1 split produced an empty train/dev/test split")
    return TrajectorySplit(train_idx, dev_idx, test_idx, train_groups, dev_groups, test_groups)


def split_meta(samples: list[SmokeSample], split: TrajectorySplit, config: dict[str, Any]) -> dict[str, Any]:
    train_groups = set(split.train_groups)
    dev_groups = set(split.dev_groups)
    test_groups = set(split.test_groups)
    suite_counts: dict[str, int] = {}
    for sample in samples:
        suite_counts[sample.suite] = suite_counts.get(sample.suite, 0) + 1
    return {
        "sample_count": len(samples),
        "train_samples": len(split.train_idx),
        "dev_samples": len(split.dev_idx),
        "test_samples": len(split.test_idx),
        "suite_counts": suite_counts,
        "train_groups": split.train_groups,
        "dev_groups": split.dev_groups,
        "test_groups": split.test_groups,
        "episode_heldout": not (train_groups & dev_groups or train_groups & test_groups or dev_groups & test_groups),
        "split_group_key": config["split_group_key"],
        "sample_ids": [sample.sample_id for sample in samples],
        "sources": [sample.source for sample in samples],
    }


def split_subset_budget(total_count: int, root_count: int) -> list[int]:
    base = total_count // root_count
    remainder = total_count % root_count
    return [base + (1 if index < remainder else 0) for index in range(root_count)]


def load_training_samples(config: dict[str, Any]) -> tuple[list[SmokeSample], TrajectorySplit, dict[str, Any]]:
    roots = configured_data_roots(config)
    requested_count = config.get("sample_count", "all")
    sample_strategy = str(config.get("sample_strategy", "first"))
    sample_ids_path = config.get("sample_ids_path")
    per_root_rows: list[dict[str, Any]] = []

    if sample_ids_path is not None:
        if len(roots) != 1:
            raise ValueError("sample_ids_path currently supports exactly one data root")
        sample_ids = load_sample_ids(Path(sample_ids_path))
        samples = load_smoke_samples(roots[0], sample_ids=sample_ids)
        per_root_rows.append({"data_root": str(roots[0]), "loaded": len(samples), "selected": len(samples), "selection": "sample_ids_path"})
        selection_mode = "sample_ids_path"
    elif sample_count_is_full(requested_count):
        samples = []
        for root in roots:
            root_samples = load_smoke_samples(root, max_samples=None, sample_strategy=sample_strategy)
            samples.extend(root_samples)
            per_root_rows.append({"data_root": str(root), "loaded": len(root_samples), "selected": len(root_samples), "selection": "full_dataset"})
        selection_mode = "full_dataset"
    else:
        total_count = int(requested_count)
        budgets = split_subset_budget(total_count, len(roots))
        samples = []
        multiplier = int(config.get("sample_pool_multiplier", 1))
        for root, budget in zip(roots, budgets):
            pool_count = budget * multiplier
            pool = load_smoke_samples(root, max_samples=pool_count, sample_strategy=sample_strategy)
            selected = select_evenly_spaced(pool, budget) if len(pool) > budget else pool
            samples.extend(selected)
            per_root_rows.append({"data_root": str(root), "loaded": len(pool), "selected": len(selected), "selection": "subset"})
        selection_mode = "subset"

    split = make_split(samples, config)
    meta = split_meta(samples, split, config)
    meta["data_roots"] = [str(root) for root in roots]
    meta["sample_count_requested"] = requested_count
    meta["selection_mode"] = selection_mode
    meta["full_dataset"] = selection_mode == "full_dataset"
    meta["per_root"] = per_root_rows
    meta["pool_samples_loaded"] = sum(int(row["loaded"]) for row in per_root_rows)
    meta["selected_samples"] = len(samples)
    return samples, split, meta


def stack_targets(samples: list[SmokeSample], horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    targets = []
    masks = []
    for sample in samples:
        targets.append(sample.actions.float()[:horizon])
        masks.append((~sample.action_is_pad.bool())[:horizon])
    return torch.stack(targets, dim=0), torch.stack(masks, dim=0)


def raw_hdf5_root_for_sample(sample: SmokeSample, config: dict[str, Any]) -> Path:
    if "raw_hdf5_roots" in config:
        roots = config["raw_hdf5_roots"]
        if sample.suite in roots:
            return Path(roots[sample.suite])
        raise KeyError(f"raw_hdf5_roots missing suite `{sample.suite}`")
    return Path(config["raw_hdf5_root"])


def load_proprio_rows(samples: list[SmokeSample], config: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    rows: list[torch.Tensor] = []
    manifest: list[dict[str, Any]] = []
    for sample in samples:
        parsed = parse_source(sample.source)
        raw_root = raw_hdf5_root_for_sample(sample, config)
        raw_path = raw_root / parsed["hdf5"]
        offset = int(parsed["offset"])
        parts = []
        with h5py.File(raw_path, "r") as handle:
            obs = handle[f"data/{parsed['demo']}"]["obs"]
            for key in config["proprio_keys"]:
                value = np.asarray(obs[key][offset], dtype=np.float32).reshape(-1)
                parts.append(value)
        proprio = np.concatenate(parts, axis=0)
        rows.append(torch.from_numpy(proprio).float())
        manifest.append(
            {
                "sample_id": sample.sample_id,
                "suite": sample.suite,
                "raw_hdf5_path": str(raw_path),
                "source": sample.source,
                "proprio_dim": int(proprio.shape[0]),
                "finite": bool(np.isfinite(proprio).all()),
            }
        )
    stacked = torch.stack(rows, dim=0)
    expected = int(config["proprio_dim"])
    if stacked.shape[1] != expected:
        raise ValueError(f"Expected proprio_dim={expected}, got {stacked.shape[1]}")
    return stacked, manifest


def fit_standardizer(values: torch.Tensor, train_idx: list[int], reduce_tokens: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    train = values[torch.tensor(train_idx, dtype=torch.long)].float()
    if reduce_tokens:
        train = train.reshape(-1, train.shape[-1])
        mean = train.mean(dim=0, keepdim=True).view(1, 1, -1)
        std = train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6).view(1, 1, -1)
    else:
        mean = train.mean(dim=0, keepdim=True)
        std = train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return mean, std


def pool_tokens(tokens: torch.Tensor) -> torch.Tensor:
    tokens = tokens.float()
    return torch.cat([tokens.mean(dim=1), tokens.std(dim=1, unbiased=False)], dim=-1)


def extract_wan_tokens(samples: list[SmokeSample], config: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]], list[dict[str, Any]]]:
    dtype = torch_dtype_from_name(str(config["torch_dtype"]))
    device = str(config["device"])
    dit = build_wan21_dit(Path(config["model_root"]), Path(config["wan_code_root"]), device=device, dtype=dtype)
    parts: list[torch.Tensor] = []
    metas: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    for state in config["wan_feature_states"]:
        start = time.time()
        tokens, stats, meta = extract_wan_token_features(
            dit=dit,
            wan_code_root=Path(config["wan_code_root"]),
            samples=samples,
            layer=int(state["layer"]),
            timestep=float(state["timestep"]),
            device=device,
            dtype=dtype,
            token_stride=int(config.get("token_stride", 1)),
        )
        parts.append(tokens)
        metas.append(meta)
        timings.append(
            {
                "stage": f"wan_tokens_layer_{meta['layer']}_timestep_{meta['timestep']}",
                "wall_seconds": time.time() - start,
                "peak_gpu_mem_mib": stats.peak_gpu_mem_mib,
                "samples": len(samples),
            }
        )
    del dit
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return torch.cat(parts, dim=1), metas, timings


def differentiable_wan_tokens_batch(
    dit: nn.Module,
    samples: list[SmokeSample],
    config: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    _, sinusoidal_embedding_1d = import_fastwam_wan(Path(config["wan_code_root"]))
    token_stride = int(config.get("token_stride", 1))
    states = list(config["wan_feature_states"])
    timestep_groups: dict[float, list[tuple[int, int]]] = {}
    for state_index, state in enumerate(states):
        timestep = float(state["timestep"])
        timestep_groups.setdefault(timestep, []).append((state_index, int(state["layer"])))

    rows: list[torch.Tensor] = []
    for sample in samples:
        selected_by_state: list[torch.Tensor | None] = [None] * len(states)
        for timestep, entries in timestep_groups.items():
            layers = {layer for _, layer in entries}
            max_layer = max(layers)
            state = _prepare_tokens(
                dit=dit,
                sinusoidal_embedding_1d=sinusoidal_embedding_1d,
                video_latent=sample.video_latent,
                context=sample.context,
                timestep=timestep,
                device=str(device),
                dtype=dtype,
            )
            tokens = state["tokens"]
            for layer_idx, block in enumerate(dit.blocks):
                tokens = block(
                    tokens,
                    state["context"],
                    state["t_mod"],
                    state["freqs"],
                    context_mask=state["context_mask"],
                    self_attn_mask=None,
                )
                if layer_idx in layers:
                    selected = tokens[:, ::token_stride]
                    for state_index, target_layer in entries:
                        if target_layer == layer_idx:
                            selected_by_state[state_index] = selected
                if layer_idx >= max_layer:
                    break
        if any(part is None for part in selected_by_state):
            raise RuntimeError("Missing differentiable Wan state; inspect wan_feature_states")
        rows.append(torch.cat([part for part in selected_by_state if part is not None], dim=1))
    return torch.cat(rows, dim=0)


def retain_raw_tokens(config: dict[str, Any]) -> bool:
    if "retain_raw_tokens" in config:
        return bool(config["retain_raw_tokens"])
    return str(config.get("training_mode", "warmup_subset")) != "full_train"


def prepare_features(samples: list[SmokeSample], split: TrajectorySplit, config: dict[str, Any]) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], list[dict[str, Any]]]:
    tokens, token_meta, timing_rows = extract_wan_tokens(samples, config)
    proprio, proprio_manifest = load_proprio_rows(samples, config)
    token_mean, token_std = fit_standardizer(tokens, split.train_idx, reduce_tokens=True)
    keep_raw_tokens = retain_raw_tokens(config)
    if keep_raw_tokens:
        norm_tokens = (tokens.float() - token_mean) / token_std
    else:
        tokens.sub_(token_mean).div_(token_std)
        norm_tokens = tokens
    pooled = pool_tokens(norm_tokens)
    pooled_mean, pooled_std = fit_standardizer(pooled, split.train_idx)
    proprio_mean, proprio_std = fit_standardizer(proprio, split.train_idx)
    timing_rows.append(
        {
            "stage": "raw_hdf5_proprio_load",
            "wall_seconds": "",
            "peak_gpu_mem_mib": "",
            "samples": len(proprio_manifest),
        }
    )
    features = {
        "tokens": norm_tokens,
        "pooled": (pooled - pooled_mean) / pooled_std,
        "proprio": (proprio.float() - proprio_mean) / proprio_std,
        "raw_proprio": proprio,
    }
    if keep_raw_tokens:
        features["raw_tokens"] = tokens
    return (
        features,
        token_meta,
        timing_rows,
    )
