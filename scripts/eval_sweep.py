"""Evaluate a frozen checkpoint across ID/OOD splits and inference iteration budgets (issue #7).

Example:
    python -m scripts.eval_sweep --checkpoint checkpoints/m2-seed42/best.pt --output-dir outputs/sweeps/m2-seed42
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation.sweep import (
    DEFAULT_BUDGETS,
    DEFAULT_TEST_SPLITS,
    evaluate_checkpoint_sweep,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to frozen best.pt checkpoint")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/wilson_v2"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_TEST_SPLITS))
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-repeats", type=int, default=50)
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    report = evaluate_checkpoint_sweep(
        checkpoint_path=args.checkpoint,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        splits=args.splits,
        budgets=args.budgets,
        batch_size=args.batch_size,
        device=args.device,
        latency_warmup=args.latency_warmup,
        latency_repeats=args.latency_repeats,
        measure_latency=not args.skip_latency,
    )

    tau_key = f"{report['selected_threshold']:.1f}"
    sel = report["results_by_threshold"][tau_key]
    print(
        f"Sweep {report['model_name']} (seed={report['seed']}, params={report['params']:,}, "
        f"tau={tau_key}, iterative={report['is_iterative']})"
    )
    for split_name, sp in sel["splits"].items():
        if report["is_iterative"]:
            curve = ", ".join(
                f"T={s['iteration']}:{s['strict_solve_rate']:.3f}" for s in sp["per_step"]
            )
            print(f"  {split_name:12s} | {curve}")
        else:
            s = sp["summary"]
            print(
                f"  {split_name:12s} | strict={s['strict_solve_rate']:.3f}, "
                f"IoU={s['mean_iou']:.3f}"
            )


if __name__ == "__main__":
    main()
