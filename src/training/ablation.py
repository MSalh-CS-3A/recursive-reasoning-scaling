"""Controlled M1 (final-only) vs M2 (intermediate mean) supervision ablation (issue #6).

Two entry points:

- `compare_supervision_runs` compares an M1 run and an M2 run trained separately with the shared
  entry point (`scripts/train.py` or the Colab notebook), as in the issue #20 register. It checks
  that the two runs are paired (same data, settings and budget, and the same initial-weight and
  batch-order hashes when the trainer recorded them), then reports M2 - M1 on validation.
- `run_supervision_ablation` trains both models in one process for a local check of the pairing.
  Its runs are not registered runs.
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

# Config keys allowed to differ between paired M1 and M2 runs.
_PAIR_FREE_PREFIXES = ("model.name", "training.supervision", "compute", "data.dataset_root")
# Run-identity hashes written by the trainer (issue #20); older runs may lack them.
_PAIR_HASHES = ("init_state_sha256", "train_ids_sha256", "val_ids_sha256", "epoch_orders_sha256")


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


def _flatten(config: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _paired_settings(config: dict) -> dict[str, object]:
    return {
        key: value
        for key, value in _flatten(copy.deepcopy(config)).items()
        if not any(key == free or key.startswith(f"{free}.") for free in _PAIR_FREE_PREFIXES)
    }


def check_supervision_pair(meta_m1: dict, meta_m2: dict) -> list[str]:
    """Return the reasons why two `run_metadata.json` dicts are not a paired M1/M2 comparison."""
    problems = []
    for meta, expected, label in ((meta_m1, "final", "M1"), (meta_m2, "mean", "M2")):
        supervision = meta["model_stats"].get("supervision")
        if supervision != expected:
            problems.append(f"{label} run has supervision {supervision!r}, expected {expected!r}")
    for key in ("dataset_id", "seed", "train_samples", "val_samples"):
        if meta_m1.get(key) != meta_m2.get(key):
            problems.append(f"{key} differs: {meta_m1.get(key)!r} vs {meta_m2.get(key)!r}")
    for section, key in (
        ("model_stats", "params"),
        ("model_stats", "estimated_conv_macs_per_sample"),
        ("training_stats", "optimizer_steps"),
    ):
        if meta_m1[section][key] != meta_m2[section][key]:
            problems.append(f"{key} differs: {meta_m1[section][key]!r} vs {meta_m2[section][key]!r}")
    settings_m1, settings_m2 = _paired_settings(meta_m1["config"]), _paired_settings(meta_m2["config"])
    for key in sorted(settings_m1.keys() | settings_m2.keys()):
        if settings_m1.get(key) != settings_m2.get(key):
            problems.append(f"config {key} differs: {settings_m1.get(key)!r} vs {settings_m2.get(key)!r}")
    hashes_m1, hashes_m2 = meta_m1.get("hashes") or {}, meta_m2.get("hashes") or {}
    for key in _PAIR_HASHES:
        if hashes_m1.get(key) and hashes_m2.get(key) and hashes_m1[key] != hashes_m2[key]:
            problems.append(f"{key} differs: {hashes_m1[key][:12]} vs {hashes_m2[key][:12]}")
    return problems


def _pair_summary(meta_m1: dict, meta_m2: dict) -> dict:
    """Validation results of a paired M1/M2 comparison and the M2 - M1 differences."""

    def run_entry(meta: dict) -> dict:
        ev = meta["evaluation"]
        return {
            "run_id": meta.get("run_id"),
            "params": meta["model_stats"]["params"],
            "macs": meta["model_stats"]["estimated_conv_macs_per_sample"],
            "training_seconds": meta["training_stats"]["training_seconds"],
            "best_epoch": meta["training_stats"]["best_epoch"],
            "selected_threshold": ev["selected_threshold"],
            "val_strict_at_0_5": ev["val_at_fixed_threshold"]["strict_solve_rate"],
            "val_iou_at_0_5": ev["val_at_fixed_threshold"]["mean_iou"],
            "val_strict_at_tau": ev["val_at_selected_threshold"]["strict_solve_rate"],
            "val_iou_at_tau": ev["val_at_selected_threshold"]["mean_iou"],
        }

    m1, m2 = run_entry(meta_m1), run_entry(meta_m2)
    hashes_m1, hashes_m2 = meta_m1.get("hashes") or {}, meta_m2.get("hashes") or {}
    return {
        "seed": meta_m1["seed"],
        "dataset_id": meta_m1["dataset_id"],
        "train_samples": meta_m1["train_samples"],
        "val_samples": meta_m1["val_samples"],
        "params_equal": m1["params"] == m2["params"],
        "macs_equal": m1["macs"] == m2["macs"],
        "optimizer_steps_equal": (
            meta_m1["training_stats"]["optimizer_steps"] == meta_m2["training_stats"]["optimizer_steps"]
        ),
        # Hashes recorded by both runs and found equal; missing ones could not be checked.
        "hashes_checked": [key for key in _PAIR_HASHES if hashes_m1.get(key) and hashes_m2.get(key)],
        "m1": m1,
        "m2": m2,
        "delta_m2_minus_m1": {
            key: m2[key] - m1[key]
            for key in ("val_strict_at_0_5", "val_iou_at_0_5", "val_strict_at_tau", "val_iou_at_tau")
        },
    }


def compare_supervision_runs(m1_dir: Path | str, m2_dir: Path | str) -> dict:
    """Compare an M1 run and an M2 run trained separately; raise ValueError if they are not paired."""
    meta_m1 = json.loads((Path(m1_dir) / "run_metadata.json").read_text(encoding="utf-8"))
    meta_m2 = json.loads((Path(m2_dir) / "run_metadata.json").read_text(encoding="utf-8"))
    problems = check_supervision_pair(meta_m1, meta_m2)
    if problems:
        raise ValueError(f"{m1_dir} and {m2_dir} are not a paired M1/M2 comparison: " + "; ".join(problems))
    return _pair_summary(meta_m1, meta_m2)


def run_supervision_ablation(
    base_config: dict,
    train_dataset,
    val_dataset,
    output_dir: Path | str,
    seed: int | None = None,
) -> dict:
    """Train M1 (`final`) and M2 (`mean`) in one process as a local pairing check, and save a summary.

    Registered runs of the issue #20 plan are trained separately with the shared entry point and
    compared with `compare_supervision_runs`.
    """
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

    problems = check_supervision_pair(meta_m1, meta_m2)
    if problems:
        raise AssertionError("Paired M1/M2 runs diverged in settings: " + "; ".join(problems))
    summary = _pair_summary(meta_m1, meta_m2)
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
    """Load YAML config, construct Wilson v2 train/val subsets and run the local M1 vs M2 check."""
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
