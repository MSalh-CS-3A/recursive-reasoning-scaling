"""Tests for scripts/benchmark_env.py (issue #1)."""

import torch

from scripts.benchmark_env import format_markdown, resolve_device, run_benchmark


def test_cpu_benchmark_and_markdown_summary():
    profiles = (
        {"name": "tiny_test", "hidden_channels": 8, "batch_size": 4, "iterations": 2, "grid_size": 15},
    )
    report = run_benchmark(device_arg="cpu", warmup=1, repeats=2, profiles=profiles)
    assert report["environment"]["device_used"] == "cpu"
    assert len(report["benchmarks"]) == 1
    entry = report["benchmarks"][0]
    assert entry["params"] > 0
    assert entry["median_step_ms"] > 0
    assert entry["samples_per_sec"] > 0
    assert entry["est_pilot_1k_50ep_min"] >= entry["est_smoke_32_50ep_min"]
    markdown = format_markdown(report)
    assert "tiny_test" in markdown
    assert "PyTorch" in markdown


def test_resolve_device_auto_returns_valid_device():
    device = resolve_device("auto")
    assert device.type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        assert device.type == "cpu"
