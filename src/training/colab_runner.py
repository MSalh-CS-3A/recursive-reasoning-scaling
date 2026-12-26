"""Orchestration helpers for running Chebli's Research B GPU experiment phases on Colab T4.

Keeps all training loops, model loading and sweep orchestration inside `src/` so that
`notebooks/colab_research_b.ipynb` remains a thin, reviewable launcher complying with
CONTRIBUTING.md and tests/test_notebooks.py.
"""

from __future__ import annotations

from pathlib import Path

from src.evaluation.plotting import generate_all_report_artifacts
from src.evaluation.sweep import (
    DEFAULT_BUDGETS,
    DEFAULT_TEST_SPLITS,
    evaluate_checkpoint_sweep,
)
from src.training.trainer import run_training_from_config

# Exact Research B (Chebli) training matrix from issue #20:
CHEBLI_PHASES: dict[str, tuple[tuple[str, int, str], ...]] = {
    "pilot": (
        ("configs/pilot_m0_params.yaml", 42, "pilot/m0_params/seed42"),
        ("configs/pilot_m2.yaml", 42, "pilot/m2/seed42"),
    ),
    "round1": (
        ("configs/exp_m0_params.yaml", 42, "full/m0_params/seed42"),
        ("configs/exp_m2.yaml", 42, "full/m2/seed42"),
    ),
    "round2": (
        ("configs/exp_m0_compute.yaml", 123, "full/m0_compute/seed123"),
        ("configs/exp_m1.yaml", 123, "full/m1/seed123"),
    ),
    "round3": (
        ("configs/exp_m0_params.yaml", 456, "full/m0_params/seed456"),
        ("configs/exp_m1.yaml", 456, "full/m1/seed456"),
    ),
}
CHEBLI_PHASES["all_full"] = (
    CHEBLI_PHASES["round1"] + CHEBLI_PHASES["round2"] + CHEBLI_PHASES["round3"]
)


def run_research_b_phase(
    phase: str,
    dataset_root: Path | str = Path("data/wilson_v2"),
    checkpoint_root: Path | str = Path("checkpoints"),
    sweep_root: Path | str = Path("outputs/sweeps"),
    report_root: Path | str | None = None,
    *,
    device: str = "auto",
    run_test_sweep: bool = False,
) -> dict:
    """Run one phase of Chebli's issue #20 training matrix (and optional frozen test sweep).

    Set `run_test_sweep=True` ONLY after all configurations and thresholds have been frozen
    on validation (keep test splits locked during pilot tuning).
    """
    if phase not in CHEBLI_PHASES:
        raise ValueError(f"Unknown phase '{phase}'. Choose from: {sorted(CHEBLI_PHASES)}")

    ckpt_base = Path(checkpoint_root)
    sweep_base = Path(sweep_root)
    results: dict[str, dict] = {}

    for config_path, seed, rel_id in CHEBLI_PHASES[phase]:
        run_dir = ckpt_base / rel_id
        meta = run_training_from_config(
            config_path=config_path,
            output_dir=run_dir,
            seed=seed,
            device=device,
            dataset_root=dataset_root,
            run_id=rel_id.replace("/", "-"),
        )
        entry: dict = {
            "train_val": {
                "best_epoch": meta["training_stats"]["best_epoch"],
                "training_seconds": meta["training_stats"]["training_seconds"],
                "selected_threshold": meta["evaluation"]["selected_threshold"],
                "val_strict_0_5": meta["evaluation"]["val_at_fixed_threshold"]["strict_solve_rate"],
                "val_strict_tau": meta["evaluation"]["val_at_selected_threshold"]["strict_solve_rate"],
                "val_iou_tau": meta["evaluation"]["val_at_selected_threshold"]["mean_iou"],
            }
        }
        if run_test_sweep:
            sweep_dir = sweep_base / rel_id
            sweep = evaluate_checkpoint_sweep(
                checkpoint_path=run_dir / "best.pt",
                dataset_root=dataset_root,
                output_dir=sweep_dir,
                splits=DEFAULT_TEST_SPLITS,
                budgets=DEFAULT_BUDGETS,
                device=device,
            )
            entry["sweep_summary_path"] = str(sweep_dir / "sweep_summary.json")
            entry["is_iterative"] = sweep["is_iterative"]
        results[rel_id] = entry

    if run_test_sweep and report_root is not None:
        generate_all_report_artifacts(sweep_base, report_root)

    return results
