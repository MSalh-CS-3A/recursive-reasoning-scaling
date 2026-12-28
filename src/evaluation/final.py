"""One-time evaluation of the frozen M2 and M4 system on mazes drawn after every choice.

The protocol file names the solvers, the head, the mazes and the measures. Outcomes are written once per
solver and never overwritten, so a second evaluation needs a new protocol with a new random stream.
"""

import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.fresh import canonical_topology, fresh_mazes
from src.evaluation.selection import selected_steps
from src.evaluation.trajectories import LABELS, paired_difference
from src.models.quality import VARIANTS, QualityHead
from src.revision import git_commit_sha
from src.training.quality import load_solver, score_steps

READOUTS = {"start": "Last answer at step 8", "last": "Last answer at step 16", "confidence": "Confidence at step 16",
            "m4": "M4 at step 16", "oracle": "Oracle at step 16 (uses labels)"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol(path: Path) -> dict:
    """Read the protocol and add its SHA-256, which every output records."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) | {"protocol_sha256": file_sha256(path)}


def head_topologies(data_root: Path, seeds: Sequence[int], train_per_cell: int = 2000, val_per_cell: int = 500) -> tuple[set[str], dict]:
    """Draw again the mazes that trained and selected the M4 heads. Return their topologies and content hashes."""
    seen, digests = set(), {}
    for seed in seeds:
        own: set[str] = set()  # the heads of one seed excluded their own mazes only
        for name, count in ((f"m4-train-{seed}", train_per_cell), (f"m4-val-{seed}", val_per_cell)):
            digests[name] = fresh_mazes(data_root, name, count, exclude=own)[2]["x_sha256"]
        seen |= own
    return seen, digests


def build_final_set(protocol: dict, data_root: Path, output: Path, excluded: set[str]) -> dict:
    """Draw every split once. Topologies are new with respect to `excluded`, Wilson v2 and each other."""
    if output.exists():
        raise FileExistsError(f"{output} exists. The final set is drawn once.")
    seen, info, arrays = set(excluded), {}, {}
    for split, rule in protocol["splits"].items():
        options = {k: rule[k] for k in ("like", "size") if k in rule}
        x, y, info[split] = fresh_mazes(data_root, f"{protocol['purpose']}:{split}", rule["count"], exclude=seen, **options)
        x, y = x.numpy().astype(np.uint8), y.numpy().astype(np.uint8)
        arrays[split] = {"x": x, "y": y, "length": y.sum((1, 2, 3)).astype(np.int64) - 1,
                         "topology": np.array([canonical_topology(m[0]) for m in x])}
    output.mkdir(parents=True)
    for split, values in arrays.items():
        np.savez_compressed(output / f"{split}.npz", **values)
    record = {"name": protocol["name"], "protocol_sha256": protocol["protocol_sha256"], "splits": info}
    (output / "final_set.json").write_text(json.dumps(record, indent=1))
    return record


def load_final_split(root: Path, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(root / f"{split}.npz", allow_pickle=False) as saved:
        return torch.from_numpy(saved["x"]).float(), torch.from_numpy(saved["y"]).float()


def solver_name(solver: dict) -> str:
    return f"{solver['role']}-{solver['run']}-{solver['seed']}"


def evaluate_solver(protocol: dict, solver: dict, data: dict[str, tuple[torch.Tensor, torch.Tensor]], output: Path) -> Path:
    """Run one frozen solver with the frozen head on every split and save the outcome of each step."""
    path = output / f"{solver_name(solver)}.npz"
    if path.exists():
        raise FileExistsError(f"{path} exists. Each solver is evaluated once.")
    root = Path(protocol["weights_root"])
    for item in (solver, protocol["head"]):
        if file_sha256(root / item["path"]) != item["sha256"]:
            raise ValueError(f"{item['path']} differs from the frozen protocol")
    model, threshold, _ = load_solver(root / solver["path"])
    saved = torch.load(root / protocol["head"]["path"], map_location="cpu", weights_only=True)
    variant = protocol["head"]["variant"]
    head = QualityHead(saved["state_channels"], *VARIANTS[variant]).eval()
    head.load_state_dict(saved["heads"][variant])
    arrays = {}
    for split, (x, y) in data.items():
        solved, scores = score_steps(model, {"m4": head}, x, y, threshold, protocol["budget"])
        arrays |= {f"{split}/solved": solved, f"{split}/confidence": scores["confidence"], f"{split}/m4": scores["m4"]}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def outcomes(saved, split: str, anchor: int, budget: int) -> dict[str, np.ndarray]:
    """Outcome [N] of every readout. Only the oracle uses labels to choose."""
    solved = saved[f"{split}/solved"][:, :budget]
    result = {"start": solved[:, anchor - 1], "last": solved[:, -1]}
    for name in ("confidence", "m4"):
        step = selected_steps(saved[f"{split}/{name}"][:, :budget], anchor)[:, -1:]
        result[name] = np.take_along_axis(solved, step, 1)[:, 0]
    return result | {"oracle": solved[:, anchor - 1:].any(1)}


def mean_difference(a: np.ndarray, b: np.ndarray, draws: int = 10_000, seed: int = 0) -> dict:
    """Mean over solvers [S, N] of a - b, with a 95% bootstrap interval that resamples the shared mazes."""
    gap = (a.astype(np.float64) - b).mean(0)
    values, counts = np.unique(gap, return_counts=True)
    samples = np.random.default_rng(seed).multinomial(len(gap), counts / len(gap), size=draws) @ values / len(gap)
    low, high = np.quantile(samples, (0.025, 0.975))
    return {"difference": float(gap.mean()), "low": float(low), "high": float(high)}


def summarize(protocol: dict, output: Path) -> tuple[list[dict], list[dict], dict]:
    """Return the counts per solver, the paired differences of M4, and the prespecified criteria."""
    anchor, budget = protocol["anchor"], protocol["budget"]
    rows, differences, results = [], [], {}
    for solver in protocol["solvers"]:
        run = {k: solver[k] for k in ("role", "run", "seed")}
        with np.load(output / f"{solver_name(solver)}.npz", allow_pickle=False) as saved:
            for split in protocol["splits"]:
                result = results[solver_name(solver), split] = outcomes(saved, split, anchor, budget)
                rows += [{**run, "split": split, "readout": name, "n": len(ok), "solved": int(ok.sum()),
                          "lost_since_8": int((result["start"] & ~ok).sum())} for name, ok in result.items()]
                differences += [{**run, "split": split, "against": other, **paired_difference(result["m4"], result[other])}
                                for other in ("start", "confidence")]
    for role in dict.fromkeys(s["role"] for s in protocol["solvers"]):
        names = [solver_name(s) for s in protocol["solvers"] if s["role"] == role]
        for split in protocol["splits"]:
            stacked = {k: np.stack([results[n, split][k] for n in names]) for k in ("m4", "start", "confidence")}
            differences += [{"role": role, "run": "mean", "seed": "mean", "split": split, "against": other,
                             **mean_difference(stacked["m4"], stacked[other])} for other in ("start", "confidence")]
    primary = [d for d in differences if d["role"] == "primary" and d["run"] != "mean"]

    def above(split, against, bound, key="low"):
        return all(d[key] > bound for d in primary if d["split"] == split and d["against"] == against)

    criteria = {
        "OOD-L above step 8 on every primary seed, interval above 0": above("test_ood_l", "start", 0),
        "OOD-L above confidence on every primary seed, interval above 0": above("test_ood_l", "confidence", 0),
        "ID loses at most 1 point against step 8 on every primary seed": above("test_id", "start", -0.01 - 1e-9, "difference"),
    }
    return rows, differences, criteria


def write_results(protocol: dict, final_set: Path, output: Path, report: Path) -> str:
    """Write solved.csv, differences.csv, results.json and tables.md. Return the tables."""
    rows, differences, criteria = summarize(protocol, output)
    report.mkdir(parents=True, exist_ok=True)
    for name, table in (("solved", rows), ("differences", differences)):
        with (report / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    record = {"name": protocol["name"], "protocol_sha256": protocol["protocol_sha256"], "commit": git_commit_sha(),
              "final_set_sha256": file_sha256(final_set / "final_set.json"), "criteria": criteria,
              "outcomes_sha256": {solver_name(s): file_sha256(output / f"{solver_name(s)}.npz") for s in protocol["solvers"]}}
    (report / "results.json").write_text(json.dumps(record, indent=1) + "\n")
    splits, lines = list(protocol["splits"]), []
    for role in dict.fromkeys(s["role"] for s in protocol["solvers"]):
        lines += [f"## {role}", "", "| Solver | Readout | " + " | ".join(LABELS[s] for s in splits) + " |",
                  "|---|---|" + "---:|" * len(splits)]
        table: dict = {}
        for r in (r for r in rows if r["role"] == role):
            table.setdefault((f"{r['run']}, seed {r['seed']}", r["readout"]), {})[r["split"]] = 100 * r["solved"] / r["n"]
        for readout in READOUTS:
            same = [v for (_, k), v in table.items() if k == readout]
            table["Mean", readout] = {s: sum(v[s] for v in same) / len(same) for s in splits}
        lines += [f"| {who} | {READOUTS[k]} | " + " | ".join(f"{v[s]:.1f}" for s in splits) + " |" for (who, k), v in table.items()]
        lines.append("")
    lines += ["## Criteria", "", *(f"- {'met' if met else 'NOT MET'}: {text}" for text, met in criteria.items())]
    text = "\n".join(lines) + "\n"
    (report / "tables.md").write_text(text, encoding="utf-8")
    return text
