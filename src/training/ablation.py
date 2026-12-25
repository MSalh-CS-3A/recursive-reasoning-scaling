"""Controlled M1 (final-only) vs M2 (intermediate mean) supervision ablation (issue #6).

Trains both supervision schedules on the exact same recurrent architecture, initial weights,
dataset splits, loss objective, optimizer, BPTT policy and epoch budget so supervision is the
sole experimental variable.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import yaml

from src.data.dataset import MazeDataset
from src.models import build_model
from src.training.trainer import seed_model_init, train_model


def verify_initial_parity(model_a: torch.nn.Module, model_b: torch.nn.Module, sample_x: torch.Tensor) -> None:
    """Assert two models have identical initial parameters and forward logits before training."""
    params_a = list(model_a.parameters())
    params_b = list(model_b.parameters())
    if len(params_a) != len(params_b):
        raise AssertionError("M1 and M2 parameter list lengths differ")
    for p_a, p_b in zip(params_a, params_b, strict=True):
        if not torch.equal(p_a, p_b):
            raise AssertionError("M1 and M2 initial parameter tensors differ")
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(sample_x, return_all=True)
        out_b = model_b(sample_x, return_all=True)
    if not torch.equal(out_a, out_b):
        raise AssertionError("M1 and M2 pre-training forward sequences differ")


def run_supervision_ablation(
    base_config: dict,
    train_dataset,
    val_dataset,
    output_dir: Path | str,
    seed: int | None = None,
) -> dict:
    """Run paired M1 (`final`) and M2 (`mean`) training and save a comparison summary."""
    root_out = Path(output_dir)
    root_out.mkdir(parents=True, exist_ok=True)

    run_seed = int(base_config.get("seed", 42) if seed is None else seed)

    cfg_m1 = copy.deepcopy(base_config)
    cfg_m1["seed"] = run_seed
    cfg_m1.setdefault("model", {})["name"] = "m1"
    cfg_m1.setdefault("training", {})["supervision"] = "final"

    cfg_m2 = copy.deepcopy(base_config)
    cfg_m2["seed"] = run_seed
    cfg_m2.setdefault("model", {})["name"] = "m2"
    cfg_m2.setdefault("training", {})["supervision"] = "mean"

    seed_model_init(run_seed)
    model_m1 = build_model(cfg_m1["model"])
    seed_model_init(run_seed)
    model_m2 = build_model(cfg_m2["model"])

    sample_x = train_dataset[0][0].unsqueeze(0)
    verify_initial_parity(model_m1, model_m2, sample_x)

    meta_m1 = train_model(
        model=model_m1,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=cfg_m1,
        output_dir=root_out / f"m1-seed{run_seed}",
        run_id=f"m1-seed{run_seed}",
    )
    meta_m2 = train_model(
        model=model_m2,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=cfg_m2,
        output_dir=root_out / f"m2-seed{run_seed}",
        run_id=f"m2-seed{run_seed}",
    )

    ev1 = meta_m1["evaluation"]
    ev2 = meta_m2["evaluation"]
    summary = {
        "seed": run_seed,
        "dataset_id": meta_m1["dataset_id"],
        "train_samples": meta_m1["train_samples"],
        "val_samples": meta_m1["val_samples"],
        "params_equal": meta_m1["model_stats"]["params"] == meta_m2["model_stats"]["params"],
        "macs_equal": (
            meta_m1["model_stats"]["estimated_conv_macs_per_sample"]
            == meta_m2["model_stats"]["estimated_conv_macs_per_sample"]
        ),
        "optimizer_steps_equal": (
            meta_m1["training_stats"]["optimizer_steps"]
            == meta_m2["training_stats"]["optimizer_steps"]
        ),
        "m1": {
            "params": meta_m1["model_stats"]["params"],
            "macs": meta_m1["model_stats"]["estimated_conv_macs_per_sample"],
            "training_seconds": meta_m1["training_stats"]["training_seconds"],
            "best_epoch": meta_m1["training_stats"]["best_epoch"],
            "selected_threshold": ev1["selected_threshold"],
            "val_strict_at_0_5": ev1["val_at_fixed_threshold"]["strict_solve_rate"],
            "val_iou_at_0_5": ev1["val_at_fixed_threshold"]["mean_iou"],
            "val_strict_at_tau": ev1["val_at_selected_threshold"]["strict_solve_rate"],
            "val_iou_at_tau": ev1["val_at_selected_threshold"]["mean_iou"],
        },
        "m2": {
            "params": meta_m2["model_stats"]["params"],
            "macs": meta_m2["model_stats"]["estimated_conv_macs_per_sample"],
            "training_seconds": meta_m2["training_stats"]["training_seconds"],
            "best_epoch": meta_m2["training_stats"]["best_epoch"],
            "selected_threshold": ev2["selected_threshold"],
            "val_strict_at_0_5": ev2["val_at_fixed_threshold"]["strict_solve_rate"],
            "val_iou_at_0_5": ev2["val_at_fixed_threshold"]["mean_iou"],
            "val_strict_at_tau": ev2["val_at_selected_threshold"]["strict_solve_rate"],
            "val_iou_at_tau": ev2["val_at_selected_threshold"]["mean_iou"],
        },
        "delta_m2_minus_m1": {
            "val_strict_at_0_5": (
                ev2["val_at_fixed_threshold"]["strict_solve_rate"]
                - ev1["val_at_fixed_threshold"]["strict_solve_rate"]
            ),
            "val_iou_at_0_5": (
                ev2["val_at_fixed_threshold"]["mean_iou"]
                - ev1["val_at_fixed_threshold"]["mean_iou"]
            ),
            "val_strict_at_tau": (
                ev2["val_at_selected_threshold"]["strict_solve_rate"]
                - ev1["val_at_selected_threshold"]["strict_solve_rate"]
            ),
            "val_iou_at_tau": (
                ev2["val_at_selected_threshold"]["mean_iou"]
                - ev1["val_at_selected_threshold"]["mean_iou"]
            ),
        },
    }
    (root_out / f"ablation_summary_seed{run_seed}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_supervision_ablation_from_config(
    config_path: Path | str,
    output_dir: Path | str,
    *,
    seed: int | None = None,
    device: str | None = None,
    max_epochs: int | None = None,
    dataset_root: Path | str | None = None,
    train_per_cell_limit: int | None = None,
    val_per_cell_limit: int | None = None,
    no_resume: bool = False,
) -> dict:
    """Load YAML config, construct Wilson v2 train/val subsets and run M1 vs M2 ablation."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if device is not None:
        config.setdefault("compute", {})["device"] = device
    if max_epochs is not None:
        config.setdefault("training", {})["max_epochs"] = int(max_epochs)
    if dataset_root is not None:
        config.setdefault("data", {})["dataset_root"] = str(dataset_root)
    if train_per_cell_limit is not None:
        config.setdefault("data", {})["train_per_cell_limit"] = int(train_per_cell_limit)
    if val_per_cell_limit is not None:
        config.setdefault("data", {})["validation_per_cell_limit"] = int(val_per_cell_limit)
    if no_resume:
        config.setdefault("compute", {})["checkpoint_resume"] = False

    data_cfg = config["data"]
    root = Path(data_cfg["dataset_root"])
    train_ds = MazeDataset(root, split="train", per_cell_limit=data_cfg.get("train_per_cell_limit"))
    val_ds = MazeDataset(root, split="validation", per_cell_limit=data_cfg.get("validation_per_cell_limit"))
    return run_supervision_ablation(config, train_ds, val_ds, output_dir, seed=seed)
