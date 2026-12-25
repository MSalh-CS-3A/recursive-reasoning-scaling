"""Train a maze-solving model from a YAML config (issue #4).

Example (32-sample CPU smoke test):
    python -m scripts.train --config configs/cpu_smoke.yaml --output-dir outputs/runs/m0_smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data.dataset import MazeDataset
from src.models import build_model
from src.training import seed_model_init, train_model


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
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint resume")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
    if args.device is not None:
        config.setdefault("compute", {})["device"] = args.device
    if args.max_epochs is not None:
        config.setdefault("training", {})["max_epochs"] = args.max_epochs
    if args.num_blocks is not None:
        config.setdefault("model", {})["num_blocks"] = args.num_blocks
    if args.loss is not None:
        config.setdefault("loss", {})["name"] = args.loss
    if args.no_resume:
        config.setdefault("compute", {})["checkpoint_resume"] = False

    data_cfg = config["data"]
    dataset_root = Path(data_cfg["dataset_root"])
    train_ds = MazeDataset(
        dataset_root,
        split="train",
        per_cell_limit=data_cfg.get("train_per_cell_limit"),
    )
    val_ds = MazeDataset(
        dataset_root,
        split="validation",
        per_cell_limit=data_cfg.get("validation_per_cell_limit"),
    )

    seed_model_init(int(config.get("seed", 42)))
    model = build_model(config["model"])
    metadata = train_model(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        config=config,
        output_dir=args.output_dir,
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
