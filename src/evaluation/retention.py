"""Measure strict retention relative to a fixed anchor on frozen trajectories."""

import csv
from collections import defaultdict
from pathlib import Path


def retention_table(files: list[Path], anchor: int = 8, policy: str = "calibrated") -> str:
    """Join solved flags by maze identity at each budget, including nonconsecutive budgets."""
    lines = ["| Model | Split | Steps | Anchor solves | Kept | Lost | Gained | Solve rate |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for file in files:
        groups = defaultdict(lambda: defaultdict(dict))
        with file.open(newline="", encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                if r["threshold_policy"] != policy:
                    continue
                by_step = groups[r["model_name"], r["seed"], r["split"]]
                batch = by_step[int(r["steps"])]
                if r["maze_id"] in batch or r["solved"] not in {"0", "1"}:
                    raise ValueError("Duplicate example or invalid solved flag")
                batch[r["maze_id"]] = r["solved"] == "1"
        if not groups:
            raise ValueError(f"No rows for policy {policy}")
        for (model, seed, split), by_step in groups.items():
            if anchor not in by_step or max(by_step) <= anchor:
                raise ValueError("Missing anchor or later step")
            start = by_step[anchor]
            before = sum(start.values())
            for t in sorted(k for k in by_step if k > anchor):
                end = by_step[t]
                if start.keys() != end.keys():
                    raise ValueError("Budget example sets differ")
                kept = sum(start[i] and end[i] for i in start)
                total = sum(end.values())
                lines.append(f"| {model} ({seed}) | {split} | {anchor}→{t} | {before}/{len(end)} | "
                             f"{kept} | {before-kept} | {total-kept} | {total/len(end):.2%} |")
    return "\n".join(lines)
