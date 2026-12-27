"""Config-driven launchers for recurrent memory experiments on Wilson v2."""

import json
from collections.abc import Sequence
from pathlib import Path

import yaml

from src.training.m0_comparison import WILSON_V2
from src.training.progress import LiveProgress, format_run_summary
from src.training.trainer import run_training_from_config


def train_memory_trial(
    configs: Sequence[str | Path], data: Path, runs: Path, *, seed: int, attempt: int,
    device: str = "auto", smoke: bool = False,
) -> list[Path]:
    """Run explicit YAML files in order. Keep abbreviated CPU runs in a separate namespace."""
    if not configs or type(attempt) is not int or attempt < 1:
        raise ValueError("Provide a nonempty list of configurations and a positive attempt")
    files = [Path(c) for c in configs]
    settings = [yaml.safe_load(c.read_text()) for c in files]
    names = [s["model"]["name"] for s in settings]
    if len(set(names)) != len(names) or not set(names) <= {"m2", "m3", "m3_ungated"}:
        raise ValueError("Select one configuration per model from m2, m3 and m3_ungated")
    if json.loads((data / "dataset.json").read_text())["dataset_id"] != WILSON_V2:
        raise ValueError("Expected Wilson v2")
    if len({c.stem for c in files}) != len(files):
        raise ValueError("Use distinct configuration filenames")
    if any(c["model"]["train_iterations"] != 8 or c["training"]["supervision"] != "mean" for c in settings):
        raise ValueError("This comparison assumes eight steps with mean supervision")
    if any(c["training"] != settings[0]["training"] or c["loss"] != settings[0]["loss"]
           or c["data"] != settings[0]["data"] or
           c["model"]["hidden_channels"] != settings[0]["model"]["hidden_channels"] for c in settings):
        raise ValueError("Match width, training, loss and data settings before starting")
    paths = []
    hashes = {}
    for config, name in zip(files, names, strict=True):
        phase = "smoke" if smoke else "runs"
        run_id = f"memory/{phase}/{config.stem}/{seed}/{attempt:02d}"
        directory = runs / run_id
        meta = run_training_from_config(
            config, directory, dataset_root=data, seed=seed, run_id=run_id, device=device,
            max_epochs=1 if smoke else None, train_per_cell_limit=8 if smoke else None,
            val_per_cell_limit=2 if smoke else None, on_epoch_end=LiveProgress(directory, title=run_id),
        )
        print(format_run_summary(meta))
        paths.append(directory)
        hashes[name] = meta["hashes"]
    for key in ("train_ids_sha256", "val_ids_sha256", "epoch_orders_sha256"):
        values = {v[key] for v in hashes.values()}
        if len(values) != 1 or not all(values):
            raise ValueError(f"Unpaired run: {key}")
    if "m3" in hashes and "m3_ungated" in hashes:
        if hashes["m3"]["init_state_sha256"] != hashes["m3_ungated"]["init_state_sha256"]:
            raise ValueError("The two M3 models started from different weights")
    return paths


def include_m2_reference(paths: Sequence[Path], reference: Path | None) -> list[Path]:
    """Reuse the completed M2 run only for a matching comparison, without training it."""
    if reference is None:
        return list(paths)
    if not (reference / "best.pt").is_file():
        raise FileNotFoundError(reference / "best.pt")
    meta = json.loads((reference / "run_metadata.json").read_text())
    if meta["config"]["model"]["name"] != "m2" or meta["dataset_id"] != WILSON_V2:
        raise ValueError("Expected an M2 Wilson v2 reference")

    def pairing_fields(run: dict) -> tuple:
        cfg = run["config"]
        return (
            run["dataset_id"], run["seed"], cfg["training"], cfg["loss"],
            cfg["model"]["hidden_channels"], cfg["model"]["train_iterations"],
            *(run["hashes"][k] for k in ("train_ids_sha256", "val_ids_sha256", "epoch_orders_sha256")),
        )

    for path in paths:
        trial = json.loads((path / "run_metadata.json").read_text())
        if trial["config"]["model"]["name"] == "m2" or pairing_fields(trial) != pairing_fields(meta):
            raise ValueError("Duplicate or unmatched M2 reference. Check CONFIGS, seed and training settings.")
    print(f"Reusing M2 from {reference} at revision {meta['git_commit']}")
    return [*paths, reference]


def memory_archive(paths: Sequence[Path]) -> Path:
    """Distinguish model combinations, seed and attempt in the download name."""
    names = "-".join(p.parent.parent.name for p in paths)
    seed = paths[0].parent.name
    return paths[0].parents[2] / f"{names}-{seed}-{paths[0].name}.zip"
