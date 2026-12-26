"""Summaries of the M1/M2 stability trials (docs/STABILITY_TRIALS.md).

Each trial run is trained with the shared entry point and evaluated with the frozen-checkpoint sweep
(`scripts/eval_sweep.py`) on validation and the development OOD splits. These helpers read the
`sweep_summary.json` files and report, at the calibrated threshold, the strict solve rate at the
training budget, at the largest budget and at the best budget of each split.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

TRIAL_SPLITS: tuple[str, ...] = ("validation", "test_ood_l", "test_size_21")
STABILITY_TOLERANCE = 0.01


def trial_label(config: dict) -> str:
    """Short variant name, for example `m1_gru_prog`, from a run's training config."""
    model = config.get("model", {})
    training = config.get("training", {})
    update = str(model.get("update", "residual"))
    norm = str(model.get("state_norm", "none"))
    block = "gru" if update == "gru" else ("rms" if norm == "rms" else "ref")
    if update == "gru" and norm == "rms":
        block = "gru_rms"
    prog = "_prog" if (training.get("progressive") or {}).get("alpha") else ""
    return f"{model.get('name', 'model')}_{block}{prog}"


def summarize_trial_sweep(path: Path | str) -> dict:
    """Strict solve rate per split at the training budget, the largest budget and the best budget."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    config = data.get("config") or {}
    tau = float(data["selected_threshold"])
    splits = data["results_by_threshold"][f"{tau:.1f}"]["splits"]
    train_t = data.get("train_iterations")
    row = {"variant": trial_label(config), "path": str(path), "seed": data.get("seed"),
           "params": data.get("params"), "tau": tau, "train_iterations": train_t, "splits": {}}
    for split, report in splits.items():
        by_t = {int(s["iteration"]): float(s["strict_solve_rate"]) for s in report.get("per_step", [])}
        if not by_t:
            by_t = {int(train_t or 1): float(report["summary"]["strict_solve_rate"])}
        best_t = max(by_t, key=lambda t: (by_t[t], -t))
        row["splits"][split] = {
            "at_train": by_t.get(train_t),
            "at_max": by_t[max(by_t)],
            "max_budget": max(by_t),
            "best": by_t[best_t],
            "best_budget": best_t,
            "by_budget": by_t,
        }
    val = row["splits"].get("validation")
    row["stable"] = (
        None if val is None or val["at_train"] is None
        else val["at_max"] >= val["at_train"] - STABILITY_TOLERANCE
    )
    return row


def format_trials_markdown(rows: Sequence[dict], splits: Sequence[str] = TRIAL_SPLITS) -> str:
    """Markdown table: one row per trial, strict solve at T_train / best (budget) / T_max per split."""
    header = ["Variant", "Seed", "Params", "Stable"]
    for split in splits:
        header.append(f"{split}: T_train / best (T) / T_max")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in sorted(rows, key=lambda r: (r["variant"], r["seed"] or 0)):
        cells = [f"`{row['variant']}`", str(row["seed"]), f"{row['params']:,}",
                 {True: "yes", False: "no", None: "-"}[row["stable"]]]
        for split in splits:
            s = row["splits"].get(split)
            if s is None:
                cells.append("-")
                continue
            at_train = "-" if s["at_train"] is None else f"{s['at_train']:.3f}"
            cells.append(f"{at_train} / {s['best']:.3f} ({s['best_budget']}) / {s['at_max']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summarize_trials(sweeps_dir: Path | str) -> list[dict]:
    """Summaries of every `sweep_summary.json` under `sweeps_dir`."""
    paths = sorted(Path(sweeps_dir).rglob("sweep_summary.json"))
    if not paths:
        raise FileNotFoundError(f"No sweep_summary.json under {sweeps_dir}")
    return [summarize_trial_sweep(path) for path in paths]
