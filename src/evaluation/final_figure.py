"""Figure of the final evaluation: answers over the steps, and solve rate by path length."""

from pathlib import Path

import matplotlib
import numpy as np

from src.evaluation.final import outcomes, solver_name
from src.evaluation.selection import selected_steps

INK, MUTED, GRID = "#33332f", "#8f8f88", "#ecece8"
SERIES = {"last": ("Last answer", "#9a9a94"), "confidence": ("Confidence", "#4a84c4"), "m4": ("M4", "#cf7a45")}
LENGTH_BINS = ((2, 8), (10, 14), (16, 22), (24, 28), (30, 36), (38, 54))
SMALL = ("test_id", "test_ood_l", "test_ood_e", "test_ood_le")


def rates_by_step(protocol: dict, output: Path, split: str) -> dict[str, np.ndarray]:
    """Mean solve rate over the primary solvers at every step from the anchor to the budget, in percent."""
    first, rates = protocol["anchor"] - 1, {name: [] for name in SERIES}
    for solver in (s for s in protocol["solvers"] if s["role"] == "primary"):
        with np.load(output / f"{solver_name(solver)}.npz", allow_pickle=False) as saved:
            solved = saved[f"{split}/solved"]
            rates["last"].append(solved[:, first:].mean(0))
            for name in ("confidence", "m4"):
                chosen = np.take_along_axis(solved, selected_steps(saved[f"{split}/{name}"], first + 1), 1)
                rates[name].append(chosen[:, first:].mean(0))
    return {name: 100 * np.mean(values, 0) for name, values in rates.items()}


def rates_by_length(protocol: dict, final_set: Path, output: Path) -> tuple[list[int], dict[str, list[float]]]:
    """Mazes per length bin, and mean solve rate over the primary solvers on every 15×15 maze, in percent."""
    lengths = np.concatenate([np.load(final_set / f"{s}.npz", allow_pickle=False)["length"] for s in SMALL])
    bins = [(lengths >= low) & (lengths <= high) for low, high in LENGTH_BINS]
    rates = {"start": [], "m4": []}
    for solver in (s for s in protocol["solvers"] if s["role"] == "primary"):
        with np.load(output / f"{solver_name(solver)}.npz", allow_pickle=False) as saved:
            results = [outcomes(saved, s, protocol["anchor"], protocol["budget"]) for s in SMALL]
        for name, values in rates.items():
            solved = np.concatenate([r[name] for r in results])
            values.append([solved[chosen].mean() for chosen in bins])
    return [int(b.sum()) for b in bins], {name: (100 * np.mean(v, 0)).tolist() for name, v in rates.items()}


def plot_final(protocol: dict, final_set: Path, output: Path, path: Path) -> Path:
    matplotlib.use("Agg", force=False)
    from matplotlib import pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    steps = np.arange(protocol["anchor"], protocol["budget"] + 1)
    for name, values in rates_by_step(protocol, output, "test_ood_l").items():
        label, color = SERIES[name]
        left.plot(steps, values, color=color, linewidth=2)
        left.annotate(f"{label} {values[-1]:.0f}%", (steps[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=9, color=INK)
    left.set(title="Long paths (OOD-L), by step", xlabel="Inference step", ylabel="Solved mazes (%)", xlim=(steps[0], steps[-1] + 3.2),
             xticks=steps[::2], ylim=(0, 104))
    counts, rates = rates_by_length(protocol, final_set, output)
    places = np.arange(len(counts))
    for name, label, color, shift in (("start", "Step 8", SERIES["last"][1], -0.2), ("m4", "M4 at step 16", SERIES["m4"][1], 0.2)):
        right.bar(places + shift, rates[name], 0.37, color=color, label=label)
        for place, value in zip(places + shift, rates[name], strict=True):
            right.annotate(f"{value:.0f}", (place, value), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8, color=INK)
    right.set(title="All 15×15 final mazes, by path length", xlabel="Path length (edges) and number of mazes",
              xticks=places, xticklabels=[f"{a}–{b}\n{n:,}" for (a, b), n in zip(LENGTH_BINS, counts, strict=True)])
    right.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(length=0, labelsize=9, labelcolor=INK)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.title.set(fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
