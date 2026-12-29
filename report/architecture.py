"""Vector diagrams of the solver and selector. Run python -m report.architecture from the root."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from report.figures import BLUE, DEST, INK, OUT, PROTOCOL, ROOT, TEAL
from src.evaluation.final import file_sha256, load_final_split
from src.training.quality import answers, load_solver

SLATE, RULE, ICE, MINT = "#495f75", "#c7d4e0", "#eaf0fc", "#e2f5ef"
WIDTH = 500


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, label, size=8, color=INK, bold=False, align="center"):
    ax.text(x, y, label, va="center", ha=align, color=color, fontsize=size,
            weight="bold" if bold else "normal")


def heading(ax, y, letter, title, note):
    text(ax, 3, y, letter, 10, TEAL, True, "left")
    text(ax, 19, y, title, 10, INK, True, "left")
    text(ax, 497, y, note, 8, SLATE, False, "right")


def line(ax, points, color=SLATE, lw=1, arrow=False):
    x, y = zip(*points, strict=True)
    ax.plot(x, y, c=color, lw=lw, solid_joinstyle="round", solid_capstyle="round")
    if arrow:
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", lw=lw,
                                    mutation_scale=8, color=color, shrinkA=0, shrinkB=0))


def block(ax, x, y, w, title, sub, fc=ICE, color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y-15), w, 30, boxstyle="round,pad=0,rounding_size=3",
                                fc=fc, ec=color, lw=.8))
    text(ax, x+w/2, y-5.1, title, 8.4, color, True)
    text(ax, x+w/2, y+5.7, sub, 7.8)


def solver():
    fig, ax = canvas(236)
    heading(ax, 8, "a", "One step of the recurrent solver", "M1 and M2   /   77,441 parameters each")
    text(ax, 3, 56, r"State  $h_{t-1}$", 9, INK, True, "left")
    text(ax, 3, 85, r"Maze  $x$", 9, INK, True, "left")
    line(ax, [(60, 56), (84, 56)], arrow=True)
    line(ax, [(56, 85), (114, 85), (114, 72)], arrow=True)
    block(ax, 85, 56, 58, "Stack", "64 + 3", "#f3f6f9", SLATE)
    block(ax, 158, 56, 76, "3×3 conv", "67 → 64, ReLU")
    block(ax, 249, 56, 60, "3×3 conv", "64 → 64")
    for start, end in [(143, 157), (234, 248), (309, 324), (343, 363), (403, 416), (466, 480)]:
        line(ax, [(start, 56), (end, 56)], arrow=True)
    line(ax, [(70, 56), (70, 31), (334, 31), (334, 46)], BLUE, arrow=True)
    ax.add_patch(Circle((70, 56), 1.8, color=BLUE))
    text(ax, 201, 24, "Residual connection", 8, BLUE)
    ax.add_patch(Circle((334, 56), 8.8, fc="white", ec=BLUE, lw=1.1))
    text(ax, 334, 55.5, "+", 12, BLUE, True)
    ax.add_patch(Rectangle((364, 41), 39, 30, fc=INK))
    text(ax, 383.5, 55, r"$h_t$", 12, "white")
    line(ax, [(383.5, 41), (383.5, 30), (412, 30)], BLUE, arrow=True)
    text(ax, 417, 30, "Next step", 8.2, BLUE, True, "left")
    block(ax, 417, 56, 49, "1×1 conv", "64 → 1")
    text(ax, 489, 56, r"$z_t$", 11)
    text(ax, 156, 85, r"At step 1, a 3×3 convolution maps the maze to the initial state $h_0$.", 8.3,
         SLATE, False, "left")
    line(ax, [(3, 100), (497, 100)], RULE, .7)

    heading(ax, 114, "b", "Which weights and which losses?", "Eight blocks during training")
    for x, label in [(3, "Model"), (63, "Block weights"), (343, "Direct supervision")]:
        text(ax, x, 132, label, 8, SLATE, True, "left")
    for row, (name, shared, every) in enumerate([
        ("M0", False, False), ("M0-DS", False, True), ("M1", True, False), ("M2", True, True)
    ]):
        y = 150 + 23*row
        text(ax, 3, y, name, 8.6, INK, True, "left")
        for t in range(8):
            x = 63 + t*34
            if t:
                line(ax, [(x-7, y), (x, y)], SLATE, .7)
            ax.add_patch(Rectangle((x, y-7.5), 27, 15, facecolor=ICE if shared else "#eff3f6",
                                   edgecolor=BLUE if shared else "#95a7b8", lw=.65))
            text(ax, x+13.5, y, r"$\theta$" if shared else rf"$\theta_{t+1}$", 9,
                 BLUE if shared else INK)
            if every or t == 7:
                line(ax, [(x+2, y+7.4), (x+25, y+7.4)], TEAL, 2.4)
        text(ax, 343, y, "All eight steps" if every else "Final step only", 8.5, INK, False, "left")
    fig.savefig(DEST / "solver.pdf")
    plt.close(fig)


def example():
    """Reuse the held-out example from Fig. 1. Labels play no role in choosing its answer."""
    split, index = "test_ood_l", 62
    solver = next(s for s in PROTOCOL["solvers"] if s["role"] == "primary" and s["seed"] == 42)
    weights = Path(PROTOCOL["weights_root"]) / solver["path"]
    assert file_sha256(weights) == solver["sha256"]
    model, threshold, _ = load_solver(weights)
    inputs, targets = load_final_split(ROOT / "mazes", split)
    x = inputs[index:index+1]
    with np.load(OUT / "primary-run2-42.npz") as saved:
        q = saved[f"{split}/m4"][index, 7:16]
        confidence = saved[f"{split}/confidence"][index, 7:16]
        ok = saved[f"{split}/solved"][index, 7:16]
    assert q.argmax() + 8 == 10 and confidence.argmax() + 8 == 13
    assert ok[q.argmax()] and not ok[confidence.argmax()]
    _, _, z = list(answers(model, x, 10, threshold))[-1]
    mask = z[0, 0].numpy() >= 0
    assert np.array_equal(mask, targets[index, 0].numpy())
    return x[0].numpy(), z[0, 0].sigmoid().numpy(), mask, q


def grid(ax, x, y, side, maze, values=None, show_path=False):
    wall, start, goal = maze.astype(bool)
    unit = side / len(wall)
    for i, j in np.ndindex(wall.shape):
        if values is not None and not show_path:
            color = plt.cm.Blues(.05 + .95*values[i, j])
        elif show_path and values[i, j]:
            color = TEAL
        else:
            color = INK if wall[i, j] else "#f4f6f8"
        ax.add_patch(Rectangle((x+j*unit, y+i*unit), unit+.03, unit+.03, fc=color, lw=0))
        if (values is None or show_path) and (start[i, j] or goal[i, j]):
            ax.add_patch(Circle((x+(j+.5)*unit, y+(i+.5)*unit), unit*.49, fc="white", ec=INK, lw=.55))


def selector():
    maze, probability, mask, scores = example()
    fig, ax = canvas(205)
    heading(ax, 8, "a", "M4 scores a complete prediction", "One shared selector   /   5,825 parameters")
    grid(ax, 4, 23, 39, maze)
    grid(ax, 61, 23, 39, maze, probability)
    text(ax, 52, 43, "+", 11, SLATE)
    text(ax, 23, 70, r"Maze $x$", 8)
    text(ax, 81, 70, r"$\sigma(u_t)$", 8.5)
    for left, right in [(102, 125), (201, 216), (292, 307), (377, 392), (445, 463)]:
        line(ax, [(left, 43), (right, 43)], arrow=True)
    block(ax, 126, 43, 75, "3×3 conv", "4 → 32, ReLU", MINT, TEAL)
    block(ax, 217, 43, 75, "3×3 conv", "32 → 16, ReLU", MINT, TEAL)
    block(ax, 308, 43, 69, "Max pool", "over space", MINT, TEAL)
    block(ax, 393, 43, 52, "Linear", "16 → 1", MINT, TEAL)
    text(ax, 480, 43, r"$q_t$", 12, TEAL, True)
    text(ax, 164, 70, "32 feature maps", 7.9, SLATE)
    text(ax, 254, 70, "16 feature maps", 7.9, SLATE)
    text(ax, 342, 70, "16 values", 7.9, SLATE)
    text(ax, 480, 70, "Score", 8, SLATE)
    line(ax, [(3, 84), (497, 84)], RULE, .7)
    heading(ax, 97, "b", "Which mask survives to step 16?", "Same maze as Figure 1   /   seed 42")
    xs = np.arange(9)*36 + 42
    ys = 127 - scores*4.4
    for level in (0, -4, -8, -12):
        y = 127-level*4.4
        text(ax, 28, y, str(level), 7.6, SLATE, False, "right")
        line(ax, [(34, y), (341, y)], RULE, .5)
    text(ax, 5, 112, r"Score $q_t$", 8, SLATE, False, "left")
    ax.plot(xs, ys, color=BLUE, lw=1.4, marker="o", ms=4, zorder=3)
    ax.plot(xs[2:], np.minimum.accumulate(ys)[2:], color=TEAL, lw=1.1, ls=(0, (4, 2)))
    ax.scatter(xs[2], ys[2], s=51, c=TEAL, edgecolors="white", lw=.8, zorder=5)
    text(ax, 114, 112, f"Peak {scores.max():.2f}", 8.5, TEAL, True)
    text(ax, 259, 115, "Best score so far", 8, TEAL, True)
    for t, x in enumerate(xs, 8):
        text(ax, x, 192, str(t), 8.4, TEAL if t == 10 else INK, t == 10)
    text(ax, 3, 192, "Step", 8, SLATE, False, "left")
    line(ax, [(343, 154), (381, 154)], TEAL, 1.4, True)
    grid(ax, 397, 110, 75, maze, mask, True)
    text(ax, 434, 195, "Return step 10", 8.6, TEAL, True)
    fig.savefig(DEST / "selector.pdf")
    plt.close(fig)


if __name__ == "__main__":
    solver()
    selector()
