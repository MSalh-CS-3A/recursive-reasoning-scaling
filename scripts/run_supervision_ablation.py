"""Run paired M1 (final-only) vs M2 (intermediate mean) supervision ablation (issue #6).

Example:
    python -m scripts.run_supervision_ablation --config configs/pilot_m2.yaml --output-dir checkpoints/ablation_pilot
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training import run_supervision_ablation_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--train-per-cell-limit", type=int, default=None)
    parser.add_argument("--val-per-cell-limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    summary = run_supervision_ablation_from_config(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        max_epochs=args.max_epochs,
        dataset_root=args.dataset_root,
        train_per_cell_limit=args.train_per_cell_limit,
        val_per_cell_limit=args.val_per_cell_limit,
        no_resume=args.no_resume,
    )
    m1, m2, delta = summary["m1"], summary["m2"], summary["delta_m2_minus_m1"]
    print(
        f"M1 (final) | val@0.5 strict={m1['val_strict_at_0_5']:.3f} IoU={m1['val_iou_at_0_5']:.3f} "
        f"| val@tau={m1['selected_threshold']:.1f} strict={m1['val_strict_at_tau']:.3f} "
        f"| time={m1['training_seconds']:.1f}s"
    )
    print(
        f"M2 (mean)  | val@0.5 strict={m2['val_strict_at_0_5']:.3f} IoU={m2['val_iou_at_0_5']:.3f} "
        f"| val@tau={m2['selected_threshold']:.1f} strict={m2['val_strict_at_tau']:.3f} "
        f"| time={m2['training_seconds']:.1f}s"
    )
    print(
        f"Delta (M2 - M1) | val@0.5 strict={delta['val_strict_at_0_5']:+.3f} "
        f"| val@tau strict={delta['val_strict_at_tau']:+.3f}"
    )


if __name__ == "__main__":
    main()
