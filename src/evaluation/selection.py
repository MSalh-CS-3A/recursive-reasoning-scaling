"""Compare ways of choosing one answer along the same frozen trajectories (M4)."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
import torch

from src.evaluation.sweep import DEFAULT_TEST_SPLITS
from src.evaluation.trajectories import ANCHOR, LABELS, paired_difference
from src.models.baseline import estimate_conv_macs
from src.models.quality import MAIN_HEAD, VARIANTS, QualityHead
from src.training.horizon import load_split
from src.training.quality import answers, load_solver, score_steps

BUDGETS = (12, 16, 24, 32, 64)
MAIN = 16
NAMES = {"raw": "Last answer", "fixed": "Fixed step", "confidence": "Confidence", "mask_max": "M4 (mask, max)",
         "mask_mean": "Mask, mean", "state_max": "Mask + state, max", "state_mean": "Mask + state, mean",
         "oracle": "Oracle (uses labels)"}


def selected_steps(scores: np.ndarray, anchor: int = ANCHOR) -> np.ndarray:
    """Return zero-based source steps [N, T]: the best score since the anchor, the earlier one on ties."""
    source = np.tile(np.arange(scores.shape[1]), (len(scores), 1))
    for t in range(anchor, scores.shape[1]):
        best = np.take_along_axis(scores, source[:, t - 1:t], 1)[:, 0]
        source[:, t] = np.where(scores[:, t] > best, t, source[:, t - 1])
    return source


def readouts(solved: np.ndarray, scores: dict[str, np.ndarray], validation_rate: Sequence[float],
             anchor: int = ANCHOR) -> dict[str, np.ndarray]:
    """Outcome [N, T] of every readout at every budget. Only the oracle sees labels at selection time."""
    rate = np.asarray(validation_rate)
    result = {"raw": solved, "fixed": solved.copy(), "oracle": solved.copy()}
    for t in range(anchor, solved.shape[1]):
        step = anchor - 1 + int(np.argmax(rate[anchor - 1:t + 1]))
        result["fixed"][:, t] = solved[:, step]
        result["oracle"][:, t] = solved[:, anchor - 1:t + 1].any(1)
    for name, values in scores.items():
        result[name] = np.take_along_axis(solved, selected_steps(values, anchor), 1)
    return result


def judgement(solved: np.ndarray, scores: np.ndarray, first: int = ANCHOR, last: int = MAIN) -> dict:
    """Does the score prefer an exact answer to a wrong answer of the same maze?

    Pairs are averaged inside each maze that has both outcomes, then over these mazes. Ties count half.
    """
    ok, values = solved[:, first - 1:last], scores[:, first - 1:last]
    mixed = ok.any(1) & ~ok.all(1)
    ok, values = ok[mixed], values[mixed]
    if not len(ok):
        return {"mixed": 0, "pair_accuracy": None, "correct_choice": None}
    pairs = ok[:, :, None] & ~ok[:, None, :]
    gap = values[:, :, None] - values[:, None, :]
    wins = ((gap > 0) + 0.5 * (gap == 0)) * pairs
    return {"mixed": len(ok), "pair_accuracy": float((wins.sum((1, 2)) / pairs.sum((1, 2))).mean()),
            "correct_choice": float(np.take_along_axis(ok, values.argmax(1)[:, None], 1).mean())}


def brier(solved: np.ndarray, logits: np.ndarray, first: int = ANCHOR, last: int = MAIN) -> float:
    q = 1 / (1 + np.exp(-np.clip(logits[:, first - 1:last].astype(np.float64), -60, 60)))
    return float(((q - solved[:, first - 1:last]) ** 2).mean())


@torch.no_grad()
def inference_cost(model, heads: dict, threshold: float, x: torch.Tensor, steps: int = MAIN, repeats: int = 5) -> list[dict]:
    """Median time per maze for the solver alone, then with each head scoring steps 8 to `steps`."""
    device = next(model.parameters()).device
    x = x[:100].to(device)
    solver_macs = (estimate_conv_macs(model, (1, 3, 15, 15), steps=2) - estimate_conv_macs(model, (1, 3, 15, 15), steps=1))
    rows = []
    for name, head in ((None, None), *heads.items()):
        times = []
        for _ in range(repeats + 1):
            start = perf_counter()
            for step, state, z in answers(model, x, steps, threshold):
                if head is not None and step >= ANCHOR:
                    head(x, state, z.sigmoid())
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(perf_counter() - start)
        macs = 0
        if head is not None:
            macs = sum(m.in_channels * m.out_channels * 9 * 225 for m in head.modules() if isinstance(m, torch.nn.Conv2d))
        rows.append({"readout": NAMES[name] if name else "Solver alone", "ms_per_maze": 1000 * float(np.median(times[1:])) / len(x),
                     "parameters": sum(p.numel() for p in head.parameters()) if head else sum(p.numel() for p in model.parameters()),
                     "mmacs_per_step": (macs if head else solver_macs) / 1e6})
    return rows


def evaluate_heads(entries: Sequence[dict], data_root: Path, output: Path, *, device: str, smoke: bool = False) -> str:
    """Evaluate every solver with its heads. Write selection.csv, judgement.csv, differences.csv, a figure and summary.md."""
    output.mkdir(parents=True, exist_ok=True)
    data = {s: load_split(data_root, s, 1 if smoke else None) for s in DEFAULT_TEST_SPLITS}
    selection, judged, differences, costs = [], [], [], []
    for entry in entries:
        model, threshold, ckpt = load_solver(entry["checkpoint"], device)
        saved = torch.load(Path(entry["heads"]) / "heads.pt", map_location="cpu", weights_only=True)
        heads = {}
        for name, weights in saved["heads"].items():
            heads[name] = QualityHead(saved["state_channels"], *VARIANTS[name]).to(device).eval()
            heads[name].load_state_dict(weights)
        run = {k: entry[k] for k in ("model", "seed", "arm")}
        for split, (dataset, x, y) in data.items():
            if dataset.dataset_id != ckpt["dataset_id"]:
                raise ValueError("Checkpoint and evaluation datasets differ")
            solved, scores = score_steps(model, heads, x, y, threshold, max(BUDGETS))
            np.savez_compressed(output / "-".join([*map(str, run.values()), split]).replace(" ", "_"),
                                solved=solved, **scores, maze_id=np.array([r["id"] for r in dataset.rows]))
            outcomes = readouts(solved, scores, saved["validation_rate_by_step"])
            start = solved[:, ANCHOR - 1]
            for name, result in outcomes.items():
                for t in (ANCHOR, *BUDGETS):
                    now = result[:, t - 1]
                    selection.append({**run, "split": split, "readout": name, "budget": t, "n": len(now), "solved": int(now.sum()),
                                      "lost": int((start & ~now).sum()), "gained": int((~start & now).sum()),
                                      "kept_throughout": int(result[:, ANCHOR - 1:t].all(1).sum()), "solved_at_8": int(start.sum())})
            for name, values in scores.items():
                judged.append({**run, "split": split, "readout": name, **judgement(solved, values),
                               "brier": brier(solved, values) if name in heads else None})
            main = MAIN_HEAD if MAIN_HEAD in heads else next(iter(heads))
            for other in ("raw@8", "fixed", "confidence", *(name for name in heads if name != main)):
                base = start if other == "raw@8" else outcomes[other][:, MAIN - 1]
                differences.append({**run, "split": split, "readout": main, "against": other, "budget": MAIN,
                                    **paired_difference(outcomes[main][:, MAIN - 1], base)})
        costs += [{**run, **row} for row in inference_cost(model, heads, threshold, data["test_id"][1])]
        print(f"Evaluated {entry['model']} seed {entry['seed']} {entry['arm']}", flush=True)
    for name, rows in (("selection", selection), ("judgement", judged), ("differences", differences), ("cost", costs)):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = ("**Smoke check only**\n\n" if smoke else "") + format_selection(selection, judged, differences, costs)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    plot_selection(entries, output)
    return summary


def _pick(rows, **match):
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def _number(value, factor=100, digits=1, sign=False) -> str:
    return "–" if value is None else f"{factor * value:{'+' if sign else ''}.{digits}f}"


def format_selection(selection, judged, differences, costs) -> str:
    splits = list(dict.fromkeys(r["split"] for r in selection))
    lines = []
    for model, seed, arm in dict.fromkeys((r["model"], r["seed"], r["arm"]) for r in selection):
        run = {"model": model, "seed": seed, "arm": arm}
        kinds = [k for k in NAMES if _pick(selection, readout=k, **run)]
        lines += [f"## {model} · seed {seed} · {arm}", "", "### Solve rate (%)", "",
                  "| Readout | Budget | " + " | ".join(LABELS[s] for s in splits) + " |", "|---|---:|" + "---:|" * len(splits)]
        for budget, names in ((ANCHOR, ["raw"]), (16, kinds), (32, kinds)):
            for name in names:
                cells = [_pick(selection, readout=name, budget=budget, split=s, **run)[0] for s in splits]
                lines.append(f"| {NAMES[name]} | {budget} | " + " | ".join(f"{100 * c['solved'] / c['n']:.1f}" for c in cells) + " |")
        lines += ["", "### Since step 8, budget 16", "", "| Split | Readout | Solved at 8 | Solved | Lost | Gained | Kept throughout |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for split in ("test_id", "test_ood_l", "test_size_21"):
            for name in kinds:
                r = _pick(selection, readout=name, budget=MAIN, split=split, **run)[0]
                lines.append(f"| {LABELS[split]} | {NAMES[name]} | {r['solved_at_8']} | {r['solved']}/{r['n']} | {r['lost']} | "
                             f"{r['gained']} | {r['kept_throughout']} |")
        lines += ["", "### Does the score recognize a correct answer? Steps 8 to 16", "",
                  "Mazes with both correct and wrong answers. 50% pair accuracy is chance.", "",
                  "| Split | Score | Mixed mazes | Pair accuracy (%) | Correct choice (%) | Brier |", "|---|---|---:|---:|---:|---:|"]
        for r in _pick(judged, **run):
            lines.append(f"| {LABELS[r['split']]} | {NAMES[r['readout']]} | {r['mixed']} | {_number(r['pair_accuracy'])} | "
                         f"{_number(r['correct_choice'])} | {_number(r['brier'], 1, 3)} |")
        lines += ["", "### Paired differences at budget 16 (points, 95% bootstrap interval over mazes)", "",
                  "| Split | Readout | Against | Difference | Interval |", "|---|---|---|---:|---:|"]
        for r in _pick(differences, **run):
            against = "Last answer at 8" if r["against"] == "raw@8" else NAMES[r["against"]]
            lines.append(f"| {LABELS[r['split']]} | {NAMES[r['readout']]} | {against} | {_number(r['difference'], sign=True)} | "
                         f"[{_number(r['low'], sign=True)}, {_number(r['high'], sign=True)}] |")
        main = {(r["split"], r["against"]): r for r in _pick(differences, readout=MAIN_HEAD, **run)}
        if main:
            checks = (("OOD-L above confidence, interval above 0", main["test_ood_l", "confidence"]["low"] > 0),
                      ("OOD-L above the fixed step, interval above 0", main["test_ood_l", "fixed"]["low"] > 0),
                      ("ID loses at most 1 point against step 8", main["test_id", "raw@8"]["difference"] >= -0.01 - 1e-9))
            lines += ["", "### Criteria for M4", "", "| Criterion | Met |", "|---|---|",
                      *(f"| {text} | {'yes' if met else 'no'} |" for text, met in checks)]
        lines += ["", "### Inference cost, 15×15, 16 steps", "", "| | Parameters | MMAC per scored step | ms per maze |", "|---|---:|---:|---:|"]
        lines += [f"| {r['readout']} | {r['parameters']:,} | {r['mmacs_per_step']:.2f} | {r['ms_per_maze']:.3f} |" for r in _pick(costs, **run)]
        lines.append("")
    return "\n".join(lines) + "\n"


def plot_selection(entries: Sequence[dict], output: Path) -> Path:
    """Solve rate against the budget for every readout. One row per solver."""
    matplotlib.use("Agg", force=False)
    from matplotlib import pyplot as plt

    splits = ("test_id", "test_ood_l", "test_ood_le", "test_size_21")
    styles = {"raw": ("#b4b4ae", "-"), "confidence": ("#5b8db8", "-"), "state_mean": ("#a583b0", "-"), "mask_max": ("#d08a5b", "-"),
              "oracle": ("#6b6b66", "--")}
    fig, axes = plt.subplots(len(entries), 4, figsize=(14, 3.2 * len(entries)), sharex=True, sharey=True, squeeze=False)
    for line, entry in zip(axes, entries, strict=True):
        rate = torch.load(Path(entry["heads"]) / "heads.pt", map_location="cpu", weights_only=True)["validation_rate_by_step"]
        for ax, split in zip(line, splits, strict=True):
            name = "-".join([entry["model"], str(entry["seed"]), entry["arm"], split]).replace(" ", "_")
            with np.load(output / f"{name}.npz") as saved:
                results = readouts(saved["solved"], {k: saved[k] for k in saved.files if k in VARIANTS or k == "confidence"}, rate)
            for kind, (color, style) in styles.items():
                if kind in results:
                    ax.plot(range(ANCHOR, results[kind].shape[1] + 1), 100 * results[kind][:, ANCHOR - 1:].mean(0),
                            color=color, linestyle=style, linewidth=2, label=NAMES[kind])
            ax.set_title(f"{entry['model']} · {entry['arm']} · {LABELS[split]}", fontsize=9)
            ax.set_ylim(0, 102)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#ecece8")
        line[0].set_ylabel("Solved (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Inference budget (steps)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(output / "selection.png", dpi=130)
    plt.close(fig)
    return output / "selection.png"


def export_quality(entries: Sequence[dict], report: Path, archive: Path) -> Path:
    """Bundle the report, the trajectories and every head with its history and metadata."""
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for file in sorted(report.iterdir()):
            bundle.write(file, Path("report") / file.name)
        for entry in entries:
            folder = Path(entry["heads"])
            for name in ("heads.pt", "history.json", "run_metadata.json"):
                bundle.write(folder / name, Path("runs") / entry["model"] / entry["arm"].replace(" ", "_") / str(entry["seed"]) / name)
        bundle.writestr("entries.json", json.dumps([{k: str(v) for k, v in e.items()} for e in entries], indent=1))
    return archive
