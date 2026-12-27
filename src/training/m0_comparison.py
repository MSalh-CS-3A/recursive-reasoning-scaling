"""Run the exploratory M0 block-supervision control on the Wilson v2 development set."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from src.evaluation.plotting import aggregate_multi_seed_sweeps, format_summary_markdown
from src.evaluation.retention import retention_table
from src.evaluation.sweep import evaluate_checkpoint_sweep
from src.training.ablation import check_supervision_pair
from src.training.progress import LiveProgress, format_run_summary
from src.training.trainer import run_training_from_config

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
WILSON_V2 = "bbf2723b4de8cd9579d19b9af9e2520b41b2f42614bb3e8a03071dac2857da8b"
# Per-cell train/validation limits and maximum epochs. None uses the experiment config.
PROFILES = {"smoke": (8, 2, 1), "pilot": (250, 50, 10), "full": (None, None, None)}
GROUPS = {"solo": ("m0_ds",), "duo": ("m0_ds", "m0_compute"), "trio": ("m0_ds", "m0_compute", "m2")}


def train_comparison(
    data: Path, runs: Path, *, profile: str, group: str, seeds: Sequence[int], attempt: int, device: str = "auto"
) -> list[Path]:
    """Train or resume each model with identical batch orders within a seed."""
    if profile not in PROFILES or group not in GROUPS:
        raise ValueError(f"Unknown profile or group: {profile}, {group}")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Use a positive integer attempt")
    if not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct integer seeds in [0, 2**32)")
    if json.loads((data / "dataset.json").read_text())["dataset_id"] != WILSON_V2:
        raise ValueError("Expected the frozen Wilson v2 dataset")
    train_limit, val_limit, epochs = PROFILES[profile]
    paths = []
    for seed in seeds:
        results = {}
        for name in GROUPS[group]:
            run_id = f"m0-comparison/{profile}/{name}/{seed}/{attempt:02d}"
            path = runs / run_id
            meta = run_training_from_config(
                CONFIGS / f"exp_{name}.yaml", path, dataset_root=data, seed=seed,
                device=device, run_id=run_id, max_epochs=epochs,
                train_per_cell_limit=train_limit, val_per_cell_limit=val_limit,
                on_epoch_end=LiveProgress(path, plot_every=5, title=run_id),
            )
            print(format_run_summary(meta))
            paths.append(path)
            results[name] = meta
        orders = {m["hashes"]["epoch_orders_sha256"] for m in results.values()}
        if len(orders) != 1 or not all(orders):
            raise ValueError(f"Missing or different batch orders for seed {seed}")
        if "m0_compute" in results:
            problems = check_supervision_pair(results["m0_compute"], results["m0_ds"])
            if problems or not all(all(m["hashes"].values()) for m in results.values()):
                raise ValueError(f"Unverified M0 pairing for seed {seed}: {problems}")
            print(f"Seed {seed}: M0 initialization and batch order verified.")
    return paths


def evaluate_comparison(
    paths: Sequence[Path], data: Path, archive: Path, *, device: str = "auto", smoke: bool = False,
    budgets: Sequence[int] = (8, 16), compare_confidence: bool = False,
) -> str:
    """Score frozen checkpoints at both thresholds and export only the requested runs."""
    if 8 not in budgets:
        raise ValueError("Include the training anchor at eight steps")
    dev = "dev_memory" if compare_confidence else "dev"
    readouts = []
    summaries = []
    rows = []
    for path in paths:
        print(f"Evaluating {path}")
        sweep = evaluate_checkpoint_sweep(
            path / "best.pt", data, path / dev, budgets=budgets, device=device,
            per_cell_limit=1 if smoke else None, measure_latency=not smoke, compare_confidence=compare_confidence,
        )
        summaries.append(path / dev / "sweep_summary.json")
        for policy, result in sweep["results_by_policy"].items():
            for split, report in result["splits"].items():
                for item in report.get("readout_comparison", []):
                    readouts.append(dict(model=sweep["model_name"], seed=sweep["seed"], policy=policy,
                                         split=split, **item))
                steps = report["per_step"] if report["is_iterative"] else [report["summary"]]
                for step in steps:
                    rows.append((sweep["model_name"], sweep["seed"], policy, result["probability_threshold"],
                                 split, report["n"], step.get("iteration", "fixed"),
                                 step["strict_solve_rate"], step["mean_iou"]))
    table = format_summary_markdown(aggregate_multi_seed_sweeps(summaries))
    summary = ("**Smoke check only**" if smoke else "**Wilson v2 development**") + " · calibrated · T=8\n\n" + table
    if all(row[6] != "fixed" for row in rows) and max(budgets) > 8:
        summary += "\n\n" + retention_table([p / dev / "per_example_predictions.csv" for p in paths])
    if readouts and 16 in budgets:
        summary += ("\n\n**Whole-answer memory · calibrated Wilson exact matches**\n\n"
                    "| Model | Split | Readout | Anchor | T | Solved | Lost | Gained | Kept throughout |\n"
                    "|---|---|---|---:|---:|---:|---:|---:|---:|")
        for row in readouts:
            if row["policy"] == "calibrated" and row["step"] == 16:
                summary += ("\n| {model} | {split} | {readout} | {anchor} | {step} | {solved}/{n} |"
                            " {lost} | {gained} | {kept_continuously} |").format(**row)
    archive.parent.mkdir(parents=True, exist_ok=True)
    scores = archive.with_suffix(".csv")
    with scores.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "seed", "policy", "threshold", "split", "n", "step", "strict", "iou"))
        writer.writerows(rows)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("summary.md", summary)
        bundle.write(scores, "scores.csv")
        if readouts:
            memory_csv = archive.with_suffix(".readouts.csv")
            with memory_csv.open("w", newline="", encoding="utf-8") as stream:
                readout_writer = csv.DictWriter(stream, fieldnames=list(readouts[0]))
                readout_writer.writeheader()
                readout_writer.writerows(readouts)
            bundle.write(memory_csv, "readouts.csv")
        for path in paths:
            for file in ("run_metadata.json", "history.json", "progress.png",
                         f"{dev}/sweep_summary.json", f"{dev}/per_example_predictions.csv"):
                if (path / file).is_file():
                    bundle.write(path / file, Path(*path.parts[-3:]) / file)
    return summary
