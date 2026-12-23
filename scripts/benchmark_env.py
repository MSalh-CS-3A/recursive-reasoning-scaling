"""Verify Python/PyTorch/CUDA environment and benchmark representative recurrent CNN steps.

Addresses issue #1: record hardware/software versions, verify CPU fallback or CUDA GPU,
and estimate training runtimes for the smoke (32), pilot (1,000) and full (10,000) profiles
described in docs/COMPUTE.md and docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


DEFAULT_PROFILES: tuple[dict[str, int | str], ...] = (
    {"name": "smoke_w16_b8_t4", "hidden_channels": 16, "batch_size": 8, "iterations": 4, "grid_size": 15},
    {"name": "pilot_w16_b16_t8", "hidden_channels": 16, "batch_size": 16, "iterations": 8, "grid_size": 15},
    {"name": "pilot_w32_b16_t8", "hidden_channels": 32, "batch_size": 16, "iterations": 8, "grid_size": 15},
    {"name": "pilot_w64_b64_t8", "hidden_channels": 64, "batch_size": 64, "iterations": 8, "grid_size": 15},
)


class BenchmarkRecurrentCNN(nn.Module):
    """Minimal weight-shared residual CNN matching the protocol shape for timing estimates."""

    def __init__(self, hidden_channels: int, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.block = nn.Sequential(
            nn.Conv2d(hidden_channels + in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, iterations: int) -> torch.Tensor:
        h = torch.relu(self.stem(x))
        for _ in range(iterations):
            h = h + self.block(torch.cat([h, x], dim=1))
        return self.head(h)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device option: {requested}")
    return torch.device(requested)


def git_commit_sha() -> str | None:
    root = Path(__file__).resolve().parents[1]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_environment(device: torch.device) -> dict:
    cuda_available = torch.cuda.is_available()
    gpu_info = None
    if cuda_available:
        index = device.index if device.type == "cuda" and device.index is not None else 0
        props = torch.cuda.get_device_properties(index)
        gpu_info = {
            "name": torch.cuda.get_device_name(index),
            "total_memory_mb": round(props.total_memory / (1024 ** 2), 1),
            "compute_capability": f"{props.major}.{props.minor}",
            "device_count": torch.cuda.device_count(),
        }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit_sha(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_cores": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "cuda_available": cuda_available,
        "device_used": str(device),
        "gpu": gpu_info,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_profile(
    profile: dict[str, int | str],
    device: torch.device,
    warmup: int = 3,
    repeats: int = 10,
    epochs: int = 50,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    hidden = int(profile["hidden_channels"])
    batch_size = int(profile["batch_size"])
    iterations = int(profile["iterations"])
    grid_size = int(profile["grid_size"])

    model = BenchmarkRecurrentCNN(hidden_channels=hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    x = torch.randn(batch_size, 3, grid_size, grid_size, device=device)
    y = (torch.rand(batch_size, 1, grid_size, grid_size, device=device) > 0.9).float()

    def train_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, iterations=iterations)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        train_step()
    _sync(device)

    step_times = []
    for _ in range(repeats):
        start = perf_counter()
        train_step()
        _sync(device)
        step_times.append(perf_counter() - start)

    median_s = float(np.median(step_times))
    mean_s = float(np.mean(step_times))
    throughput = batch_size / median_s
    peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else None
    )

    def estimate_minutes(dataset_size: int) -> float:
        steps_per_epoch = math.ceil(dataset_size / batch_size)
        return round((steps_per_epoch * epochs * median_s) / 60.0, 2)

    return {
        "name": str(profile["name"]),
        "hidden_channels": hidden,
        "batch_size": batch_size,
        "iterations": iterations,
        "grid_size": grid_size,
        "params": sum(p.numel() for p in model.parameters()),
        "median_step_ms": round(median_s * 1000.0, 2),
        "mean_step_ms": round(mean_s * 1000.0, 2),
        "samples_per_sec": round(throughput, 1),
        "peak_gpu_memory_mb": peak_mb,
        "est_smoke_32_50ep_min": estimate_minutes(32),
        "est_pilot_1k_50ep_min": estimate_minutes(1000),
        "est_full_10k_50ep_min": estimate_minutes(10000),
    }


def format_markdown(report: dict) -> str:
    env = report["environment"]
    gpu_desc = env["gpu"]["name"] if env["gpu"] else "None (CPU fallback)"
    lines = [
        f"**Device:** `{env['device_used']}` | **GPU:** {gpu_desc} | **CPU cores:** {env['cpu_cores']} (torch threads: {env['torch_num_threads']})",
        f"**Versions:** Python `{env['python']}`, PyTorch `{env['torch']}`, NumPy `{env['numpy']}`, CUDA available: `{env['cuda_available']}`",
        "",
        "| Profile | Params | Batch | Iter | Step (ms) | Samples/s | Est. Smoke (32, 50ep) | Est. Pilot (1k, 50ep) | Est. Full (10k, 50ep) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["benchmarks"]:
        lines.append(
            f"| `{r['name']}` | {r['params']:,} | {r['batch_size']} | {r['iterations']} | "
            f"{r['median_step_ms']:.1f} | {r['samples_per_sec']:.1f} | "
            f"{r['est_smoke_32_50ep_min']:.2f} min | {r['est_pilot_1k_50ep_min']:.2f} min | {r['est_full_10k_50ep_min']:.1f} min |"
        )
    return "\n".join(lines)


def run_benchmark(device_arg: str = "auto", warmup: int = 3, repeats: int = 10, profiles=DEFAULT_PROFILES) -> dict:
    device = resolve_device(device_arg)
    env = collect_environment(device)
    results = [benchmark_profile(p, device=device, warmup=warmup, repeats=repeats) for p in profiles]
    return {"environment": env, "warmup": warmup, "repeats": repeats, "benchmarks": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(device_arg=args.device, warmup=args.warmup, repeats=args.repeats)
    print(format_markdown(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved benchmark report to {args.output}")


if __name__ == "__main__":
    main()
