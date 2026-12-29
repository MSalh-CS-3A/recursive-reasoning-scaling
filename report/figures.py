"""Rebuild the paper's data figures from the frozen artifacts. Run as python -m report.figures.

The architecture diagrams are TikZ sources (fig/system.tex and fig/models.tex). This script draws the
predictions they show, so that every maze in the paper comes from a released solver.
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, Rectangle

from src.evaluation.final import file_sha256, load_final_split, load_protocol, solver_name
from src.evaluation.final_figure import LENGTH_BINS, rates_by_length, rates_by_step
from src.training.quality import answers, load_solver

DEST = Path(__file__).parent / "fig"
PROTOCOL = load_protocol(Path("configs/final_evaluation.yaml"))
ROOT = Path("checkpoints") / PROTOCOL["name"]
OUT = ROOT / "outcomes"
PRIMARY = [s for s in PROTOCOL["solvers"] if s["role"] == "primary"]
FIRST, LAST = PROTOCOL["anchor"], PROTOCOL["budget"]
# The same colors are defined in preamble.tex for the TikZ figures.
INK, MUTED, WALL, FLOOR = "#2b3440", "#6d7884", "#56657a", "#f6f4ef"
BLUE, TEAL, RED, GOLD, GRAY = "#4f76ad", "#23897c", "#c4593b", "#e3a83a", "#a9b2bd"
# Scores printed in fig/system.tex for the maze of Figure 1.
SHOWN_SCORES = {8: -8.7, 9: -8.8, 10: 0.8, 16: -11.2}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRAY})


def save(fig, name):
    fig.savefig(DEST / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)


def paint(ax, maze, mask=None, target=None):
    """Draw a maze [3,H,W] and a predicted mask. Labels only color the errors."""
    wall, start, goal = maze.astype(bool)
    side = len(wall)
    ax.set(xlim=(0, side), ylim=(side, 0), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), side, side, fc=WALL, lw=0))
    for i, j in np.ndindex(wall.shape):
        if not wall[i, j]:
            ax.add_patch(Rectangle((j, i), 1.01, 1.01, fc=FLOOR, lw=0))
    for i, j in np.ndindex(wall.shape):
        if mask is not None and mask[i, j]:
            ax.add_patch(Rectangle((j, i), 1.01, 1.01, fc=TEAL if target[i, j] else RED, lw=0))
        elif mask is not None and target[i, j]:
            ax.add_patch(Circle((j+.5, i+.5), .36, fc=GOLD, lw=0))
    for i, j in np.argwhere(start | goal):
        ax.add_patch(Circle((j+.5, i+.5), .47 if side < 20 else .75, fc="white", ec=INK, lw=.6))


def predictions(solver, split, index):
    """Return (maze, target, {step: mask}) and check every step against the archived outcome."""
    weights = Path(PROTOCOL["weights_root"]) / solver["path"]
    assert file_sha256(weights) == solver["sha256"]
    model, threshold, _ = load_solver(weights)
    inputs, targets = load_final_split(ROOT / "mazes", split)
    x, target = inputs[index:index+1], targets[index, 0].numpy().astype(bool)
    masks = {t: z[0, 0].numpy() >= 0 for t, _, z in answers(model, x, LAST, threshold)}
    with np.load(OUT / f"{solver_name(solver)}.npz") as saved:
        assert np.array_equal([np.array_equal(m, target) for m in masks.values()], saved[f"{split}/solved"][index])
        scores = saved[f"{split}/m4"][index]
    return x[0].numpy(), target, masks, scores


def error_label(mask, target):
    count = int(np.count_nonzero(mask != target))
    return "exact" if not count else f"{count} error" + "s" * (count > 1)


def example():
    """Figure 1 and the predictions of the system diagram: one long path that is solved for a single step."""
    maze, target, masks, scores = predictions(PRIMARY[0], "test_ood_l", 62)
    picked = int(scores[FIRST-1:].argmax()) + FIRST
    assert picked == 10 and [t for t in masks if np.array_equal(masks[t], target)] == [10]
    assert all(abs(scores[t-1] - value) <= .051 for t, value in SHOWN_SCORES.items())
    fig, axes = plt.subplots(1, 6, figsize=(7.1, 1.22))
    fig.subplots_adjust(wspace=.095, left=0, right=1, top=1, bottom=0)
    for ax, t in zip(axes, [0, 8, 9, 10, 11, 16], strict=True):
        paint(ax, maze, masks.get(t), target)
        ax.set_title(f"Step {t}" if t else "Input", fontsize=8.5, weight="bold", pad=4)
        label = f"{target.sum() - 1} edges" if not t else "exact, kept by M4" if t == picked else error_label(masks[t], target)
        ax.text(.5, -.055, label, transform=ax.transAxes, ha="center", va="top",
                color=TEAL if t == picked else INK, weight="bold" if t == picked else "normal")
    save(fig, "trajectory")
    for t in (0, 1, 2, 8, 9, 10, 16):
        fig, ax = plt.subplots(figsize=(.6, .6))
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        paint(ax, maze, masks.get(t), target)
        fig.savefig(DEST / f"example_{t}.pdf", metadata={"CreationDate": None})
        plt.close(fig)


def failures():
    """Two mazes that no primary solver solves from step 8 to 16, at the median path length of such mazes."""
    fig, axes = plt.subplots(1, 7, figsize=(7.1, 1.3), width_ratios=(1, 1, 1, .12, 1, 1, 1))
    fig.subplots_adjust(wspace=.07, left=0, right=1, top=1, bottom=0)
    axes[3].axis("off")
    for row, split in ((axes[:3], "test_ood_l"), (axes[4:], "test_size_31")):
        with np.load(ROOT / "mazes" / f"{split}.npz") as saved:
            length = saved["length"]
        solved = np.zeros(len(length), bool)
        for solver in PRIMARY:
            with np.load(OUT / f"{solver_name(solver)}.npz") as saved:
                solved |= saved[f"{split}/solved"][:, FIRST-1:].any(1)
        failed = np.flatnonzero(~solved)
        middle = np.sort(length[failed])[len(failed) // 2]
        index = int(failed[length[failed] == middle][0])
        maze, target, masks, _ = predictions(PRIMARY[0], split, index)
        print(f"{split}: {len(failed)} never solved, median length {middle}, maze {index}")
        for ax, (title, mask) in zip(row, (("True path", target), ("Step 8", masks[8]), ("Step 16", masks[16])), strict=True):
            paint(ax, maze, mask, target)
            ax.set_title(title, fontsize=8.5, weight="bold", pad=4)
            label = f"{middle} edges, {len(target)}×{len(target)}" if title == "True path" else error_label(mask, target)
            ax.text(.5, -.05, label, transform=ax.transAxes, ha="center", va="top")
    save(fig, "failures")


def style(ax, ticks):
    ax.set(ylim=(0, 105), yticks=ticks)
    ax.tick_params(length=0, pad=4)
    ax.grid(axis="y", color="#e4e7ea", lw=.6)
    ax.set_axisbelow(True)


def final_panels():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 1.95))
    fig.subplots_adjust(wspace=.24)
    series = rates_by_step(PROTOCOL, OUT, "test_ood_l")
    style(ax, range(0, 101, 25))
    ax.set(xlim=(7.8, 19.3), xticks=range(8, 17, 2), ylabel="Solved (%)", xlabel="Inference budget (steps)")
    ax.set_title("(a) Long paths (OOD-L)", loc="left", fontsize=8.5)
    for key, name, color, marker in (("last", "Last", RED, "s"), ("confidence", "Confidence", BLUE, "^"), ("m4", "M4", TEAL, "o")):
        y = series[key]
        ax.plot(range(8, 17), y, color=color, marker=marker, ms=3.2, lw=1.5)
        ax.text(16.25, y[-1], f"{name} {y[-1]:.1f}", va="center", color=color, fontsize=7.8,
                bbox={"fc": "white", "ec": "none", "pad": .6})
    counts, rates = rates_by_length(PROTOCOL, ROOT / "mazes", OUT)
    style(bx, range(0, 101, 25))
    bx.set_title(r"(b) All 15$\times$15 mazes", loc="left", fontsize=8.5)
    for key, label, color, offset in (("start", "Step 8", GRAY, -.2), ("m4", "M4", TEAL, .2)):
        bars = bx.bar(np.arange(6)+offset, rates[key], .37, label=label, color=color)
        bx.bar_label(bars, [f"{v:.0f}" for v in rates[key]], fontsize=6, padding=1.5, color=INK)
    bx.set(xticks=range(6), xticklabels=[f"{a}–{b}\n{n:,}" for (a, b), n in zip(LENGTH_BINS, counts, strict=True)],
           xlabel="Path length (edges), number of mazes", ylim=(0, 112))
    bx.tick_params(axis="x", labelsize=7.6)
    bx.legend(frameon=False, loc="upper right", handlelength=1, borderpad=0)
    save(fig, "budgets")


def horizon():
    with Path("reports/phase2_m4/horizon.csv").open() as source:
        rows = [r for r in csv.DictReader(source) if r["split"] == "test_ood_l"
                and r["run"] == "2" and r["readout"] == "raw"]
    steps = [8, 10, 12, 16, 24, 32, 64]
    fig, ax = plt.subplots(figsize=(3.25, 1.5))
    style(ax, range(0, 101, 25))
    ax.set_xscale("log", base=2)
    ax.set(xticks=steps, xticklabels=steps, xlabel="Inference steps (log scale)", ylabel="Solved (%)", ylim=(-3, 82), yticks=(0, 25, 50, 75))
    ax.minorticks_off()
    for arm, label, color, marker, place in (("phase 1", "Original", BLUE, "o", (17.3, 41)),
                                             ("control (8 steps)", "Control", RED, "s", (11.3, 29)),
                                             ("horizon 24", "Longer horizon", TEAL, "^", (27, 72))):
        group = [r for r in rows if r["training"] == arm]
        rates = [[100*int(r[f"solved_at_{t}"])/int(r["n"]) for t in steps] for r in group]
        ax.plot(steps, np.mean(rates, 0), marker=marker, ms=3.5, color=color, lw=1.5)
        ax.text(*place, label, color=color, fontsize=7.8)
    save(fig, "horizon")


if __name__ == "__main__":
    example()
    failures()
    final_panels()
    horizon()
