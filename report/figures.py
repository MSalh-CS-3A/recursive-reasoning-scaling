"""Rebuild the paper's vector figures from the frozen artifacts. Run as python -m report.figures."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle

from src.evaluation.final import file_sha256, load_final_split, load_protocol
from src.evaluation.final_figure import LENGTH_BINS, rates_by_length, rates_by_step
from src.training.quality import answers, load_solver

DEST = Path(__file__).parent / "fig"
PROTOCOL = load_protocol(Path("configs/final_evaluation.yaml"))
ROOT = Path("checkpoints") / PROTOCOL["name"]
OUT = ROOT / "outcomes"
INK, BLUE, TEAL, RED, GOLD = "#192f43", "#4064ad", "#007f74", "#c54b30", "#ffbf53"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#a0acb7"})


def save(fig, name):
    fig.savefig(DEST / f"{name}.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def trajectory():
    """Recover a single illustration, cross-checking the archived outcome of every step."""
    split, index = "test_ood_l", 62
    solver = next(s for s in PROTOCOL["solvers"] if s["role"] == "primary" and s["seed"] == 42)
    weights = Path(PROTOCOL["weights_root"]) / solver["path"]
    assert file_sha256(weights) == solver["sha256"]
    model, threshold, _ = load_solver(weights)
    inputs, targets = load_final_split(ROOT / "mazes", split)
    x, target = inputs[index:index+1], targets[index, 0].numpy().astype(bool)
    masks = {t: z[0, 0].numpy() >= 0 for t, _, z in answers(model, x, 16, threshold)}
    with np.load(OUT / "primary-run2-42.npz") as saved:
        ok = [np.array_equal(m, target) for m in masks.values()]
        assert np.array_equal(ok, saved[f"{split}/solved"][index])
        picked = int(saved[f"{split}/m4"][index, 7:].argmax()) + 8
        assert picked == 10 and sum(ok[7:]) == 1
    fig, axes = plt.subplots(1, 6, figsize=(7.1, 1.22))
    fig.subplots_adjust(wspace=0.095, left=0, right=1, top=1, bottom=0)
    walls, start, goal = x[0].numpy().astype(bool)
    for ax, t in zip(axes, [0, 8, 9, 10, 11, 16], strict=True):
        ax.set(xlim=(0, 15), ylim=(15, 0), aspect="equal")
        ax.axis("off")
        for i, j in np.ndindex(walls.shape):
            color = INK if walls[i, j] else "#f0f3f6"
            if t and masks[t][i, j]:
                color = TEAL if target[i, j] else RED
            ax.add_patch(Rectangle((j, i), 1.005, 1.005, fc=color, lw=0))
            if t and target[i, j] and not masks[t][i, j]:
                ax.add_patch(Circle((j+.5, i+.5), .39, fc=GOLD))
            if start[i, j] or goal[i, j]:
                ax.add_patch(Circle((j+.5, i+.5), .49, fc="white", ec=INK, lw=.6))
        ax.set_title("Input" if not t else f"Step {t}", fontsize=8.5, weight="bold", pad=4)
        errors = np.count_nonzero(target != masks[t]) if t else 0
        label = f"{errors} error" + ("s" if errors != 1 else "")
        ax.text(.5, -.055, "30 edges" if not t else "M4 choice" if t == picked else label,
                transform=ax.transAxes, ha="center", va="top", color=TEAL if t == picked else INK,
                weight="bold" if t == picked else "normal")
    save(fig, "trajectory")


def style(ax, ticks):
    ax.set(ylim=(0, 105), yticks=ticks)
    ax.tick_params(length=0, pad=4)
    ax.grid(axis="y", color="#dae2e8", lw=.6)
    ax.set_axisbelow(True)


def final_panels():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 2.15))
    fig.subplots_adjust(wspace=.22)
    series = rates_by_step(PROTOCOL, OUT, "test_ood_l")
    style(ax, range(0, 101, 25))
    ax.set(xlim=(7.85, 20.2), xticks=range(8, 17, 2), ylabel="Solved (%)", xlabel="Inference budget (steps)")
    ax.set_title("a   Long paths on 15 × 15 grids", loc="left", fontweight="bold", fontsize=9)
    for key, name, color, marker in (("last", "Last", RED, "s"), ("confidence", "Conf.", BLUE, "^"),
                                      ("m4", "M4", TEAL, "o")):
        y = series[key]
        ax.plot(range(8, 17), y, color=color, marker=marker, ms=3.2, lw=1.6)
        ax.text(16.32, y[-1], f"{name} {y[-1]:.1f}", va="center", color=color, weight="bold", fontsize=7.8)
    counts, rates = rates_by_length(PROTOCOL, ROOT / "mazes", OUT)
    style(bx, range(0, 101, 25))
    bx.set_title("b   All 4,500 final 15 × 15 grids", loc="left", fontweight="bold", fontsize=9)
    for key, label, color, offset in (("start", "Step 8", "#8394a9", -.2), ("m4", "M4", TEAL, .2)):
        bx.bar(np.arange(6)+offset, rates[key], .37, label=label, color=color)
    bx.set(xticks=range(6), xticklabels=[f"{a}–{b}\n{n:,}" for (a, b), n in zip(LENGTH_BINS, counts, strict=True)],
           xlabel="Path length (edges) and sample count")
    bx.tick_params(axis="x", labelsize=7.6)
    bx.legend(frameon=False, loc="upper right", handlelength=1, borderpad=0)
    save(fig, "budgets")


def horizon():
    with Path("reports/phase2_m4/horizon.csv").open() as source:
        rows = [r for r in csv.DictReader(source) if r["split"] == "test_ood_l"
                and r["run"] == "2" and r["readout"] == "raw"]
    steps = [8, 10, 12, 16, 24, 32, 64]
    fig, ax = plt.subplots(figsize=(3.25, 1.8))
    style(ax, range(0, 101, 25))
    ax.set_xscale("log", base=2)
    ax.set(xticks=steps, xticklabels=steps, xlabel="Inference steps (log scale)", ylabel="Solved (%)")
    for arm, label, color, marker in (("phase 1", "Original", BLUE, "o"),
                                      ("control (8 steps)", "Control", RED, "s"),
                                      ("horizon 24", "Longer horizon", TEAL, "^")):
        group = [r for r in rows if r["training"] == arm]
        rates = [[100*int(r[f"solved_at_{t}"])/int(r["n"]) for t in steps] for r in group]
        ax.plot(steps, np.mean(rates, 0), marker=marker, ms=3.5, color=color, label=label, lw=1.5)
    ax.legend(ncol=3, frameon=False, fontsize=7, handlelength=1, columnspacing=.9, loc="upper center")
    save(fig, "horizon")


if __name__ == "__main__":
    trajectory()
    final_panels()
    horizon()
