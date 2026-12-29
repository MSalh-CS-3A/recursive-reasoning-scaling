"""Compare M4 with a hand-written path rule on the final mazes. Run as python -m report.path_rule.

Added after the frozen evaluation. The rule has no parameter to fit and reads no label, so the used mazes
cannot favor it. It returns the first valid mask from step 8 and otherwise the last one.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.final import file_sha256, load_final_split, load_protocol, solver_name
from src.training.quality import answers, load_solver

NEIGHBORS = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])[None, None]


def is_path(mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """True [B] where a mask [B,1,H,W] avoids walls and has path degrees. Exact on mazes without cycles."""
    mask, wall, ends = mask.float(), x[:, :1], x[:, 1:].sum(1, keepdim=True)
    degree = F.conv2d(mask, NEIGHBORS, padding=1)
    wrong = (mask * wall > 0) | (ends > mask) | ((mask > 0) & (degree != 2 - ends))
    return ~wrong.flatten(1).any(1)


def check(solver: dict) -> list[dict]:
    """Apply the rule to every step of one frozen solver and compare it with the saved outcomes."""
    torch.set_num_threads(2)
    protocol = load_protocol(Path("configs/final_evaluation.yaml"))
    root, first, last = Path("checkpoints") / protocol["name"], protocol["anchor"], protocol["budget"]
    weights = Path(protocol["weights_root"]) / solver["path"]
    if file_sha256(weights) != solver["sha256"]:
        raise ValueError(f"{weights} differs from the frozen protocol")
    model, threshold, _ = load_solver(weights)
    rows = []
    with np.load(root / "outcomes" / f"{solver_name(solver)}.npz") as saved:
        for split in protocol["splits"]:
            x, _ = load_final_split(root / "mazes", split)
            valid = torch.cat([torch.stack([is_path(z >= 0, part) for _, _, z in answers(model, part, last, threshold)], 1)
                               for part in x.split(250)]).numpy()
            exact, window = saved[f"{split}/solved"][:, :last], valid[:, first - 1:]
            stop = np.where(window.any(1), window.argmax(1) + first, last)
            solved = exact[np.arange(len(exact)), stop - 1]
            rows.append({"seed": solver["seed"], "split": split, "n": len(x), "solved": int(solved.sum()),
                         "steps_where_rule_and_label_differ": int((valid != exact).sum()),
                         "mean_steps": round(float(stop.mean()), 3)})
    return rows


def main():
    protocol = load_protocol(Path("configs/final_evaluation.yaml"))
    primary = [s for s in protocol["solvers"] if s["role"] == "primary"]
    with ProcessPoolExecutor(len(primary)) as pool:
        rows = [row for part in pool.map(check, primary) for row in part]
    path = Path("reports") / protocol["name"] / "path_rule.csv"
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for split in protocol["splits"]:
        group = [r for r in rows if r["split"] == split]
        print(split, f"{100 * np.mean([r['solved'] / r['n'] for r in group]):.1f}% solved,",
              f"{np.mean([r['mean_steps'] for r in group]):.1f} steps,",
              sum(r["steps_where_rule_and_label_differ"] for r in group), "disagreements with the labels")


if __name__ == "__main__":
    main()
