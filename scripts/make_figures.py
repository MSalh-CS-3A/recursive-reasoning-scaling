"""Aggregate multi-seed sweeps and generate report tables and figures (issues #8, #9).

Example:
    python -m scripts.make_figures --sweeps-dir outputs/sweeps --output-dir reports/experiments
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation.plotting import (
    format_summary_markdown,
    generate_all_report_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-dir", type=Path, required=True, help="Root directory containing sweep_summary.json files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for tables and PNG figures")
    parser.add_argument("--train-iterations", type=int, default=8)
    args = parser.parse_args()

    aggregated = generate_all_report_artifacts(
        sweeps_dir=args.sweeps_dir,
        output_dir=args.output_dir,
        train_iterations=args.train_iterations,
    )
    print(format_summary_markdown(aggregated, target_budget=args.train_iterations))
    print(f"\nSaved aggregated tables and figures to {args.output_dir}")


if __name__ == "__main__":
    main()
