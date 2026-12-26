"""Aggregate multi-seed sweeps and generate report tables and figures (issues #8, #9).

Examples:
    python -m scripts.make_figures --sweeps-dir outputs/sweeps --phase full --output-dir reports/experiments
    python -m scripts.make_figures --sweeps path/to/a/sweep_summary.json path/to/b/sweep_summary.json --output-dir reports/experiments
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation.plotting import (
    format_gains_regressions_markdown,
    format_summary_markdown,
    generate_all_report_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-dir", type=Path, default=None, help="Root directory containing phase subdirectories")
    parser.add_argument("--phase", type=str, default=None, help="Subdirectory phase to aggregate (e.g. 'full' or 'pilot')")
    parser.add_argument("--sweeps", nargs="+", type=Path, default=None, help="Explicit list of sweep_summary.json files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for tables and PNG figures")
    parser.add_argument("--train-iterations", type=int, default=8)
    args = parser.parse_args()

    aggregated = generate_all_report_artifacts(
        sweeps_dir=args.sweeps_dir,
        output_dir=args.output_dir,
        train_iterations=args.train_iterations,
        sweep_paths=args.sweeps,
        phase=args.phase,
    )
    print(format_summary_markdown(aggregated, target_budget=args.train_iterations))
    print()
    print(format_gains_regressions_markdown(aggregated, train_iterations=args.train_iterations))
    print(f"\nSaved aggregated tables and figures to {args.output_dir}")


if __name__ == "__main__":
    main()
