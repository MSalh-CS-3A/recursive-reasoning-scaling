"""Verify Python/PyTorch/CUDA environment and benchmark representative recurrent CNN steps.

Addresses issue #1: record hardware/software versions, verify CPU fallback or CUDA GPU,
and estimate training runtimes for the smoke (32), pilot (1,000) and full (10,000) profiles
described in docs/COMPUTE.md and docs/EXPERIMENTS.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.training.benchmark import format_markdown, run_benchmark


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
