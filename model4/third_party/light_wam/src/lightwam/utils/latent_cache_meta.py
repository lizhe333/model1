from __future__ import annotations

from typing import Any


WAN_VIDEO_VAE_TEMPORAL_DOWNSAMPLE_FACTOR = 4
WAN_VIDEO_VAE_SPATIAL_DOWNSAMPLE_FACTOR = 8
WAN_VIDEO_VAE_LATENT_CHANNELS = 16


def _pick_existing(mapping: dict[str, Any] | None, keys: list[str]) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        return {}
    out: dict[str, Any] = {}
    for key in keys:
        if key in mapping:
            out[key] = mapping[key]
    return out


def _canonical_model_meta(model_cfg: dict[str, Any] | None) -> dict[str, Any]:
    return _pick_existing(
        model_cfg,
        [
            "video_backbone_type",
            "video_backbone_name",
        ],
    )


def _canonical_processor_meta(processor_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(processor_cfg, dict):
        return {}
    out = _pick_existing(
        processor_cfg,
        [
            "_target_",
            "train_transforms",
            "val_transforms",
        ],
    )
    return out


def _canonical_data_train_meta(data_train_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(data_train_cfg, dict):
        return {}

    out = _pick_existing(
        data_train_cfg,
        [
            "_target_",
            "dataset_dirs",
            "num_frames",
            "global_sample_stride",
            "action_video_freq_ratio",
            "video_size",
            "camera_key",
            "concat_multi_camera",
        ],
    )

    shape_meta = data_train_cfg.get("shape_meta")
    if isinstance(shape_meta, dict):
        images = shape_meta.get("images")
        if images is not None:
            out["shape_meta"] = {"images": images}

    processor_cfg = _canonical_processor_meta(data_train_cfg.get("processor"))
    if processor_cfg:
        out["processor"] = processor_cfg

    return out


def build_video_latent_shape_contract(
    data_train_cfg: dict[str, Any] | None,
    *,
    vae_temporal_downsample_factor: int = WAN_VIDEO_VAE_TEMPORAL_DOWNSAMPLE_FACTOR,
    vae_spatial_downsample_factor: int = WAN_VIDEO_VAE_SPATIAL_DOWNSAMPLE_FACTOR,
    vae_latent_channels: int = WAN_VIDEO_VAE_LATENT_CHANNELS,
) -> dict[str, Any]:
    """Derive the video/cache temporal contract from the dataset config."""
    if not isinstance(data_train_cfg, dict):
        return {}
    if "num_frames" not in data_train_cfg or "action_video_freq_ratio" not in data_train_cfg:
        return {}

    num_frames = int(data_train_cfg["num_frames"])
    action_video_freq_ratio = int(data_train_cfg["action_video_freq_ratio"])
    vae_temporal_downsample_factor = int(vae_temporal_downsample_factor)
    vae_spatial_downsample_factor = int(vae_spatial_downsample_factor)
    vae_latent_channels = int(vae_latent_channels)
    if num_frames < 2:
        raise ValueError(f"`num_frames` must be at least 2, got {num_frames}.")
    if action_video_freq_ratio <= 0:
        raise ValueError(
            "`action_video_freq_ratio` must be positive, "
            f"got {action_video_freq_ratio}."
        )
    if vae_temporal_downsample_factor <= 0:
        raise ValueError(
            "`vae_temporal_downsample_factor` must be positive, "
            f"got {vae_temporal_downsample_factor}."
        )
    if vae_spatial_downsample_factor <= 0 or vae_latent_channels <= 0:
        raise ValueError(
            "VAE spatial factor and latent channels must be positive, got "
            f"factor={vae_spatial_downsample_factor}, channels={vae_latent_channels}."
        )
    if (num_frames - 1) % action_video_freq_ratio != 0:
        raise ValueError(
            "`num_frames - 1` must be divisible by `action_video_freq_ratio`, "
            f"got num_frames={num_frames}, ratio={action_video_freq_ratio}."
        )

    sampled_video_frames = (num_frames - 1) // action_video_freq_ratio + 1
    if (sampled_video_frames - 1) % vae_temporal_downsample_factor != 0:
        raise ValueError(
            "Sampled video transitions must be divisible by the VAE temporal factor, "
            f"got sampled_video_frames={sampled_video_frames}, "
            f"factor={vae_temporal_downsample_factor}."
        )
    expected_latent_frames = (
        (sampled_video_frames - 1) // vae_temporal_downsample_factor + 1
    )
    contract = {
        "latent_layout": "C,T,H,W",
        "raw_video_frames": num_frames,
        "action_video_freq_ratio": action_video_freq_ratio,
        "sampled_video_frames": sampled_video_frames,
        "vae_temporal_downsample_factor": vae_temporal_downsample_factor,
        "vae_spatial_downsample_factor": vae_spatial_downsample_factor,
        "expected_latent_channels": vae_latent_channels,
        "expected_latent_frames": expected_latent_frames,
    }
    video_size = data_train_cfg.get("video_size")
    if video_size is not None:
        if not isinstance(video_size, (list, tuple)) or len(video_size) != 2:
            raise ValueError(f"`video_size` must be [H,W], got {video_size!r}.")
        video_height, video_width = (int(video_size[0]), int(video_size[1]))
        if (
            video_height % vae_spatial_downsample_factor != 0
            or video_width % vae_spatial_downsample_factor != 0
        ):
            raise ValueError(
                "Video size must be divisible by the VAE spatial factor, got "
                f"video_size={video_size}, factor={vae_spatial_downsample_factor}."
            )
        contract["video_height"] = video_height
        contract["video_width"] = video_width
        contract["expected_latent_height"] = video_height // vae_spatial_downsample_factor
        contract["expected_latent_width"] = video_width // vae_spatial_downsample_factor
    return contract


def validate_video_latent_cache_metadata(
    payload: dict[str, Any],
    *,
    expected_num_frames: int,
    expected_action_video_freq_ratio: int,
    expected_vae_temporal_downsample_factor: int = WAN_VIDEO_VAE_TEMPORAL_DOWNSAMPLE_FACTOR,
    expected_video_size: list[int] | tuple[int, int] | None = None,
    source: str = "latent cache metadata",
) -> dict[str, Any]:
    """Reject cache metadata that cannot match the active video sampling contract."""
    if not isinstance(payload, dict):
        raise TypeError(f"{source} must be a JSON object, got {type(payload)}.")
    data_train = payload.get("data_train")
    if not isinstance(data_train, dict):
        raise ValueError(f"{source} is missing the `data_train` object.")
    if "num_frames" not in data_train or "action_video_freq_ratio" not in data_train:
        raise ValueError(
            f"{source} must record `data_train.num_frames` and "
            "`data_train.action_video_freq_ratio`."
        )

    cached_num_frames = int(data_train["num_frames"])
    cached_ratio = int(data_train["action_video_freq_ratio"])
    if cached_num_frames != int(expected_num_frames):
        raise ValueError(
            f"{source} num_frames mismatch: cache={cached_num_frames}, "
            f"expected={int(expected_num_frames)}."
        )
    if cached_ratio != int(expected_action_video_freq_ratio):
        raise ValueError(
            f"{source} action_video_freq_ratio mismatch: cache={cached_ratio}, "
            f"expected={int(expected_action_video_freq_ratio)}. "
            "Use a separate cache directory for each temporal sampling ratio."
        )

    expected_data_train = {
        "num_frames": int(expected_num_frames),
        "action_video_freq_ratio": int(expected_action_video_freq_ratio),
    }
    if expected_video_size is not None:
        expected_data_train["video_size"] = list(expected_video_size)
    expected_contract = build_video_latent_shape_contract(
        expected_data_train,
        vae_temporal_downsample_factor=int(expected_vae_temporal_downsample_factor),
    )
    cached_contract = payload.get("shape_contract")
    if cached_contract is not None:
        if not isinstance(cached_contract, dict):
            raise TypeError(f"{source} `shape_contract` must be an object.")
        for key in (
            "raw_video_frames",
            "action_video_freq_ratio",
            "sampled_video_frames",
            "vae_temporal_downsample_factor",
            "vae_spatial_downsample_factor",
            "expected_latent_channels",
            "expected_latent_frames",
        ):
            if key not in cached_contract:
                raise ValueError(f"{source} `shape_contract` is missing `{key}`.")
            if int(cached_contract[key]) != int(expected_contract[key]):
                raise ValueError(
                    f"{source} shape contract mismatch for `{key}`: "
                    f"cache={cached_contract[key]}, expected={expected_contract[key]}."
                )
        for key in ("video_height", "video_width", "expected_latent_height", "expected_latent_width"):
            if key in expected_contract:
                if key not in cached_contract:
                    raise ValueError(f"{source} `shape_contract` is missing `{key}`.")
                if int(cached_contract[key]) != int(expected_contract[key]):
                    raise ValueError(
                        f"{source} shape contract mismatch for `{key}`: "
                        f"cache={cached_contract[key]}, expected={expected_contract[key]}."
                    )
    return expected_contract


def build_canonical_video_latent_meta_payload(
    *,
    format_name: str,
    storage_format: str,
    video_only: bool,
    shard_size: int | None,
    cache_dtype: str,
    mixed_precision: str | None,
    tiled: bool,
    model_cfg: dict[str, Any] | None,
    data_train_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format": format_name,
        "storage_format": storage_format,
        "video_only": video_only,
        "shard_size": shard_size,
        "cache_dtype": cache_dtype,
        "mixed_precision": mixed_precision,
        "tiled": tiled,
    }

    model_meta = _canonical_model_meta(model_cfg)
    if model_meta:
        payload["model"] = model_meta

    data_train_meta = _canonical_data_train_meta(data_train_cfg)
    if data_train_meta:
        payload["data_train"] = data_train_meta
    shape_contract = build_video_latent_shape_contract(data_train_cfg)
    if shape_contract:
        payload["shape_contract"] = shape_contract

    return payload


def canonicalize_existing_video_latent_meta_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return build_canonical_video_latent_meta_payload(
        format_name=str(payload.get("format")),
        storage_format=str(payload.get("storage_format", "sharded_v1")),
        video_only=bool(payload.get("video_only", True)),
        shard_size=payload.get("shard_size"),
        cache_dtype=str(payload.get("cache_dtype", "unknown")),
        mixed_precision=(None if payload.get("mixed_precision") is None else str(payload.get("mixed_precision"))),
        tiled=bool(payload.get("tiled", False)),
        model_cfg=payload.get("model"),
        data_train_cfg=payload.get("data_train"),
    )
