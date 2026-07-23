from __future__ import annotations

import json
import time

import torch

from model4.third_party.light_wam.src.lightwam.trainer import Wan22Trainer


class _CpuAccelerator:
    device = torch.device("cpu")
    mixed_precision = "bf16"
    is_main_process = True
    num_processes = 4

    @staticmethod
    def wait_for_everyone() -> None:
        return None


def test_benchmark_records_final_optimizer_step_metrics(tmp_path) -> None:
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.accelerator = _CpuAccelerator()
    trainer._benchmark_start_time = time.perf_counter() - 0.01
    trainer.benchmark_description = "model4 four-gpu optimizer-step smoke"
    trainer.benchmark_warmup_steps = 0
    trainer.benchmark_measure_steps = 1
    trainer.batch_size = 8
    trainer.gradient_accumulation_steps = 2
    trainer.total_params = 100
    trainer.trainable_params = 25
    trainer.global_step = 1
    trainer.output_dir = str(tmp_path)
    trainer.benchmark_output_filename = "model4_smoke_benchmark.json"

    metrics = {
        "loss": 2.5,
        "grad_norm": 0.75,
        "learning_rate": 2.0e-4,
        "optimizer_step_was_skipped": False,
        "loss_long_video_raw": 1.0,
        "loss_dynamics_raw": 0.5,
        "loss_action_raw": 0.25,
        "loss_progress_raw": 0.5,
        "loss_terminal_raw": 0.4,
        "loss_rank_raw": 0.2,
    }
    payload = trainer._finalize_benchmark(final_step_metrics=metrics)

    saved = json.loads(
        (tmp_path / "model4_smoke_benchmark.json").read_text(encoding="utf-8")
    )
    assert payload["final_step_metrics"] == metrics
    assert saved["final_step_metrics"] == metrics
    assert saved["global_step"] == 1
    assert saved["num_processes"] == 4
    assert saved["effective_global_batch_size"] == 64
    assert saved["samples_per_sec"] == saved["steps_per_sec"] * 64
    assert saved["peak_gpu_mem_scope"] == "max_across_processes_per_gpu"
