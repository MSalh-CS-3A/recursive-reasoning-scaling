"""Tests for scripts/benchmark_env.py (issue #1)."""

import json
import sys

import pytest
import torch

from scripts.benchmark_env import main
from src.models import check_model_contract
from src.models.benchmark import BenchmarkRecurrentCNN
from src.training.benchmark import format_markdown, resolve_device, run_benchmark


def test_benchmark_network_follows_the_model_contract():
    torch.manual_seed(0)
    model = BenchmarkRecurrentCNN(hidden_channels=8, default_steps=4)
    x = torch.rand(2, 3, 15, 15)
    assert check_model_contract(model, x, steps=4) is True
    with pytest.raises(ValueError, match="steps"):
        model(x, steps=0)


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


def test_benchmark_cli_saves_cpu_report(tmp_path, monkeypatch, capsys):
    output = tmp_path / "runs" / "smoke.json"
    monkeypatch.setattr(sys, "argv", [
        "benchmark_env", "--device", "cpu", "--warmup", "0", "--repeats", "1", "--output", str(output)
    ])
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["environment"]["device_used"] == "cpu"
    assert report["warmup"] == 0 and report["repeats"] == 1
    assert format_markdown(report) in capsys.readouterr().out
