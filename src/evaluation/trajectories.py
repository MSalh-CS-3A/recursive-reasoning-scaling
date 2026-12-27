"""Exact-mask trajectories over every step, with retention relative to eight steps.

On Wilson trees the target path is unique, so an exact mask is equivalent to a strict solve.
"""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
import torch

from src.evaluation.answer_memory import confidence_steps
from src.evaluation.sweep import DEFAULT_TEST_SPLITS
from src.models.baseline import build_model
from src.training.horizon import load_split
from src.training.trainer import prob_to_logit

ANCHOR = 8
TABLE_STEPS = (8, 10, 12, 16, 24, 32, 64)
LABELS = {"validation": "Validation", "test_id": "ID", "test_ood_l": "OOD-L", "test_ood_e": "OOD-E",
          "test_ood_le": "OOD-LE", "test_size_21": "21×21", "test_size_31": "31×31"}


@torch.no_grad()
def solved_by_step(model, x, y, logit_threshold: float, steps: int = 64, batch: int = 100):
    """Return boolean arrays [N, steps] for the raw answer and the confidence-selected answer."""
    model.eval()
    device = next(model.parameters()).device
    raw, selected = [], []
    for part, target in zip(x.split(batch), y.split(batch), strict=True):
        logits = model(part.to(device), steps=steps, return_all=True)
        ok = ((logits >= logit_threshold) == target.to(device)[:, None].bool()).flatten(2).all(-1)
        raw.append(ok.cpu())
        selected.append(ok.gather(1, confidence_steps(logits, ANCHOR, logit_threshold) - 1).cpu())
    return torch.cat(raw).numpy(), torch.cat(selected).numpy()


def transition_rows(solved: np.ndarray, anchor: int = ANCHOR) -> list[dict]:
    """Count solved, kept, lost and gained mazes at each step from the anchor on."""
    if solved.ndim != 2 or not 1 <= anchor <= solved.shape[1]:
        raise ValueError("Expected [N, T] outcomes and an anchor within T")
    start = solved[:, anchor - 1]
    rows = []
    for t in range(anchor, solved.shape[1] + 1):
        now = solved[:, t - 1]
        rows.append({"step": t, "n": len(solved), "solved": int(now.sum()), "kept": int((start & now).sum()),
                     "lost": int((start & ~now).sum()), "gained": int((~start & now).sum())})
    return rows


def evaluate_entries(entries: Sequence[dict], data_root: Path, output: Path, *, device: str,
                     smoke: bool = False) -> str:
    """Evaluate every checkpoint on all splits. Write transitions.csv, curves.png and summary.md."""
    output.mkdir(parents=True, exist_ok=True)
    splits = ("validation", *DEFAULT_TEST_SPLITS)
    data = {split: load_split(data_root, split, 1 if smoke else None) for split in splits}
    rows = []
    for entry in entries:
        ckpt = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
        model = build_model(ckpt["config"]["model"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        for split, (dataset, x, y) in data.items():
            if dataset.dataset_id != ckpt["dataset_id"]:
                raise ValueError("Checkpoint and evaluation datasets differ")
            both = solved_by_step(model, x, y, prob_to_logit(ckpt["selected_threshold"]))
            name = f"{entry['model']}-{entry['seed']}-{entry['arm']}-{split}".replace(" ", "_")
            np.savez_compressed(output / f"{name}.npz", raw=both[0], confidence=both[1],
                                maze_id=np.array([r["id"] for r in dataset.rows]))
            for readout, solved in zip(("raw", "confidence"), both, strict=True):
                rows += [{"model": entry["model"], "seed": entry["seed"], "arm": entry["arm"], "split": split,
                          "readout": readout, **row} for row in transition_rows(solved)]
        print(f"Evaluated {entry['model']} seed {entry['seed']} {entry['arm']}", flush=True)
    with (output / "transitions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = ("**Smoke check only**\n\n" if smoke else "") + format_summary(rows)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    plot_trajectories(rows, output / "curves.png")
    return summary


def _select(rows, **match) -> dict[int, dict]:
    return {r["step"]: r for r in rows if all(r[k] == v for k, v in match.items())}


def _runs(rows) -> list[tuple]:
    return list(dict.fromkeys((r["model"], r["seed"], r["arm"]) for r in rows))


def format_summary(rows: Sequence[dict]) -> str:
    """Solve rates by step, transitions from 8 to 16 and 64, then the criteria fixed before the runs."""
    lines = ["## Solve rate by number of steps (raw answer, %)"]
    for split in ("validation", "test_ood_l", "test_ood_le", "test_size_21", "test_size_31"):
        lines += ["", f"**{LABELS[split]}**", "", "| Model | Seed | Training | " +
                  " | ".join(f"T={t}" for t in TABLE_STEPS) + " |", "|---|---:|---|" + "---:|" * len(TABLE_STEPS)]
        for model, seed, arm in _runs(rows):
            run = _select(rows, model=model, seed=seed, arm=arm, split=split, readout="raw")
            cells = " | ".join(f"{100 * run[t]['solved'] / run[t]['n']:.1f}" for t in TABLE_STEPS)
            lines.append(f"| {model} | {seed} | {arm} | {cells} |")
    lines += ["", "## Kept, lost and gained since step 8", "",
              "| Model | Seed | Training | Split | Readout | Solved at 8 | 16: kept / lost / gained | "
              "64: kept / lost / gained |", "|---|---:|---|---|---|---:|---:|---:|"]
    for model, seed, arm in _runs(rows):
        for split in ("test_id", "test_ood_l", "test_size_21"):
            for readout in ("raw", "confidence"):
                run = _select(rows, model=model, seed=seed, arm=arm, split=split, readout=readout)
                late = " | ".join(f"{run[t]['kept']} / {run[t]['lost']} / {run[t]['gained']}" for t in (16, 64))
                lines.append(f"| {model} | {seed} | {arm} | {LABELS[split]} | {readout} | {run[8]['solved']} | {late} |")
    lines += ["", "## Criteria", "", "Stable: validation loses at most 1 point between 8 and 64 steps. "
              "Extrapolates: OOD-L is higher at 64 than at 8 steps. Raw answers only.", "",
              "| Model | Seed | Training | Validation 8→64 (points) | Stable | OOD-L 8→64 (points) | Extrapolates |",
              "|---|---:|---|---:|---|---:|---|"]
    for model, seed, arm in _runs(rows):
        change = {}
        for split in ("validation", "test_ood_l"):
            run = _select(rows, model=model, seed=seed, arm=arm, split=split, readout="raw")
            change[split] = 100 * (run[64]["solved"] - run[8]["solved"]) / run[8]["n"]
        val, ood = change["validation"], change["test_ood_l"]
        lines.append(f"| {model} | {seed} | {arm} | {val:+.1f} | {'yes' if val >= -1 - 1e-9 else 'no'} | {ood:+.1f} | "
                     f"{'yes' if ood > 0 else 'no'} |")
    return "\n".join(lines) + "\n"


def plot_trajectories(rows: Sequence[dict], path: Path) -> Path:
    """One column per split and one row per model, for the raw answer of the first seed."""
    matplotlib.use("Agg", force=False)
    from matplotlib import pyplot as plt

    models = list(dict.fromkeys(r["model"] for r in rows))
    seed = rows[0]["seed"]
    splits = ("validation", "test_ood_l", "test_ood_le", "test_size_21")
    colors = ("#9a9a94", "#5b8db8", "#d08a5b", "#7a9e7e", "#a583b0")
    fig, axes = plt.subplots(len(models), 4, figsize=(14, 3.2 * len(models)), sharex=True, sharey=True, squeeze=False)
    for line, model in zip(axes, models, strict=True):
        for ax, split in zip(line, splits, strict=True):
            arms = [arm for m, s, arm in _runs(rows) if m == model and s == seed]
            for index, arm in enumerate(arms):
                run = _select(rows, model=model, seed=seed, arm=arm, split=split, readout="raw")
                ax.plot(list(run), [100 * r["solved"] / r["n"] for r in run.values()],
                        color=colors[index % len(colors)], linewidth=2, label=arm)
            ax.axvline(ANCHOR, color="#cfcfca", linewidth=1, linestyle="--")
            ax.set_title(f"{model} · {LABELS[split]}", fontsize=10)
            ax.set_ylim(0, 102)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#ecece8")
    for ax in axes[-1]:
        ax.set_xlabel("Inference steps")
    for line in axes:
        line[0].set_ylabel("Solved (%)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def export_results(entries: Sequence[dict], report: Path, archive: Path) -> Path:
    """Bundle the report with each phase 2 checkpoint, its history and its metadata."""
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for file in sorted(report.iterdir()):
            bundle.write(file, Path("report") / file.name)
        for entry in entries:
            folder = Path(entry["checkpoint"]).parent
            label = entry["arm"].replace(" ", "_")
            for name in ("best.pt", "history.json", "run_metadata.json"):
                if (folder / name).is_file():
                    bundle.write(folder / name, Path("runs") / entry["model"] / str(entry["seed"]) / label / name)
        bundle.writestr("entries.json", json.dumps([{**e, "checkpoint": str(e["checkpoint"])} for e in entries], indent=1))
    return archive
