#!/usr/bin/env python
"""Train the model1 frozen Wan-to-VLA adapter."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in [PROJECT_ROOT, SRC_ROOT, Path("/data/users/lizhe/FastWAM/src")]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model1.runner import run_frozen_bridge_cli  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train model1: Wan Video-DiT features + VLA-Adapter action head.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def command_string(config_path: Path, output: Path) -> str:
    return (
        f"cd {PROJECT_ROOT} && "
        "conda run -n fastwam-debug env PYTHONNOUSERSITE=1 "
        f"PYTHONPATH={PROJECT_ROOT}:{SRC_ROOT}:/data/users/lizhe/FastWAM/src "
        "DIFFSYNTH_MODEL_BASE_PATH=/data/public/models/FastWAM/checkpoints "
        "DIFFSYNTH_SKIP_DOWNLOAD=true python -m model1.train "
        f"--config {config_path} --output {output}"
    )


def main() -> int:
    args = parse_args()
    return run_frozen_bridge_cli(args.config, args.output, command_string(args.config, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
