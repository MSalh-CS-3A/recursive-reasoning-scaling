"""Train a maze-solving model from a YAML config (issues #4, #6, #20).

Example (32-sample CPU smoke test):
    python -m scripts.train --config configs/cpu_smoke.yaml --output-dir checkpoints/m0_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training import run_training_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints and logs")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", type=str, default=None, choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max_epochs")
    parser.add_argument("--num-blocks", type=int, default=None, help="Override M0 num_blocks")
    parser.add_argument(
        "--loss",
        type=str,
        default=None,
        choices=("plain_bce", "weighted_free_wall_bce", "weighted_free_wall_dice_bce"),
        help="Override loss function name",
    )
    parser.add_argument(
        "--supervision",
        type=str,
        default=None,
        choices=("final", "mean"),
        help="Override supervision schedule (final for M0/M1, mean for M2)",
    )
    parser.add_argument("--dataset-root", type=Path, default=None, help="Override dataset_root")
    parser.add_argument("--train-per-cell-limit", type=int, default=None, help="Override train_per_cell_limit")
    parser.add_argument("--val-per-cell-limit", type=int, default=None, help="Override validation_per_cell_limit")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run identifier")
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint resume")
    args = parser.parse_args()

    metadata = run_training_from_config(
        config_path=args.config,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        max_epochs=args.max_epochs,
        num_blocks=args.num_blocks,
        loss_name=args.loss,
        supervision=args.supervision,
        dataset_root=args.dataset_root,
        train_per_cell_limit=args.train_per_cell_limit,
        val_per_cell_limit=args.val_per_cell_limit,
        no_resume=args.no_resume,
        run_id=args.run_id,
    )

    ev = metadata["evaluation"]
    stats = metadata["training_stats"]
    mstats = metadata["model_stats"]
    print(
        f"Run {metadata['run_id']} | params={mstats['params']:,} | "
        f"MACs={mstats['estimated_conv_macs_per_sample']:,} | "
        f"time={stats['training_seconds']:.2f}s | best_epoch={stats['best_epoch']}"
    )
    print(
        f"Train @0.5: strict={ev['train_at_fixed_threshold']['strict_solve_rate']:.3f}, "
        f"IoU={ev['train_at_fixed_threshold']['mean_iou']:.3f} | "
        f"Val @0.5: strict={ev['val_at_fixed_threshold']['strict_solve_rate']:.3f}, "
        f"IoU={ev['val_at_fixed_threshold']['mean_iou']:.3f} | "
        f"Val @tau={ev['selected_threshold']:.1f}: "
        f"strict={ev['val_at_selected_threshold']['strict_solve_rate']:.3f}, "
        f"IoU={ev['val_at_selected_threshold']['mean_iou']:.3f}"
    )


if __name__ == "__main__":
    main()
