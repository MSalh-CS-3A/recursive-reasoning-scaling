"""Reproduce the paper's trajectory counts without running or changing a solver."""

import csv
from pathlib import Path

import numpy as np

from src.evaluation.final import load_protocol, outcomes, solver_name, summarize


def main():
    protocol = load_protocol(Path("configs/final_evaluation.yaml"))
    output = Path("checkpoints") / protocol["name"] / "outcomes"
    published = Path("reports") / protocol["name"]
    counts, intervals, criteria = summarize(protocol, output)
    for rows, name in ((counts, "solved.csv"), (intervals, "differences.csv")):
        with (published / name).open() as source:
            expected = list(csv.DictReader(source))
        if [{k: str(v) for k, v in row.items()} for row in rows] != expected:
            raise ValueError(f"Recomputed results differ from {name}. Check environment and weights.")
        print(f"Matched all {len(rows)} rows of {name}")
    print(criteria)

    split = "test_ood_l"
    trajectories, choices = [], []
    print("Selection misses (seed, maze, correct steps, chosen step, number of tied maxima)")
    for solver in protocol["solvers"]:
        if solver["role"] != "primary":
            continue
        with np.load(output / f"{solver_name(solver)}.npz") as saved:
            start, end = protocol["anchor"], protocol["budget"]
            ok = saved[f"{split}/solved"][:, start-1:end]
            scores = saved[f"{split}/m4"][:, start-1:end]
            result = outcomes(saved, split, start, end)
        trajectories.append(ok)
        choices.append(result)
        for i in np.flatnonzero(result["oracle"] & ~result["m4"]):
            peak = scores[i].max()
            print(solver["seed"], i, np.flatnonzero(ok[i]) + start,
                  scores[i].argmax() + start, (scores[i] == peak).sum())

    raw = np.stack(trajectories)
    print("Mazes by number of solvers ever correct (0 to 3)", np.bincount(raw.any(2).sum(0)))
    print("Only correct between endpoints", (~raw[:, :, 0] & ~raw[:, :, -1] & raw.any(2)).sum())
    print("Raw solve rates by budget (%)", 100 * raw.mean((0, 1)))
    anchor = raw[:, :, 0]
    print("Readout, retained, lost, gained, correct")
    for name in ("last", "confidence", "m4", "oracle"):
        returned = np.stack([r[name] for r in choices])
        print(name, (returned & anchor).sum(), (~returned & anchor).sum(),
              (returned & ~anchor).sum(), returned.sum())


if __name__ == "__main__":
    main()
