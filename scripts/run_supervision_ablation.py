"""Compare M1 (final-only) and M2 (intermediate mean) supervision (issue #6).

Registered runs are trained separately with `scripts/train.py` or the Colab notebook. Compare two
of them, after checking that they are paired:

    python -m scripts.run_supervision_ablation --compare checkpoints/full/M1/42/01 checkpoints/full/M2/42/01

Local pairing check, training both models in one process (not a registered run):

    python -m scripts.run_supervision_ablation --config configs/pilot_m2.yaml --output-dir checkpoints/ablation_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.training import compare_supervision_runs, run_supervision_ablation_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("M1_RUN_DIR", "M2_RUN_DIR"))
    mode.add_argument("--config", type=Path, help="Train M1 and M2 locally from this config")
    parser.add_argument("--output-dir", type=Path, default=None, help="Where to write the summary or the runs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None, choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--train-per-cell-limit", type=int, default=None)
    parser.add_argument("--val-per-cell-limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.compare:
        summary = compare_supervision_runs(*args.compare)
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out = args.output_dir / f"supervision_pair_seed{summary['seed']}.json"
            out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        if args.output_dir is None:
            parser.error("--config needs --output-dir")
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
    checked = ", ".join(summary["hashes_checked"]) or "none recorded"
    print(f"Paired runs: seed {summary['seed']}, dataset {str(summary['dataset_id'])[:12]}, hashes checked: {checked}")
    for label, run in (("M1 (final)", m1), ("M2 (mean) ", m2)):
        print(
            f"{label} | val@0.5 strict={run['val_strict_at_0_5']:.3f} IoU={run['val_iou_at_0_5']:.3f} "
            f"| val@tau={run['selected_threshold']:.1f} strict={run['val_strict_at_tau']:.3f} "
            f"| time={run['training_seconds']:.1f}s"
        )
    print(
        f"Delta (M2 - M1) | val@0.5 strict={delta['val_strict_at_0_5']:+.3f} "
        f"| val@tau strict={delta['val_strict_at_tau']:+.3f}"
    )


if __name__ == "__main__":
    main()
