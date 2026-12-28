"""Extra Wilson mazes with the difficulty cells of a frozen split and unseen topologies."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data.identity import array_digest, read_manifest
from src.data.maze import generate_maze, path_mask, sample_endpoints, solve_bfs

BANDS = ("low", "medium", "high")


def _seed(*parts: str | int) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def canonical_topology(walls: np.ndarray) -> str:
    """Same hash as the frozen manifests: identical for the eight symmetries of a square."""
    rotations = [np.rot90(walls, k) for k in range(4)]
    return hashlib.sha256(min(v.tobytes() for r in rotations for v in (r, np.fliplr(r)))).hexdigest()


def fresh_mazes(data_root: Path, purpose: str, per_cell: int, *, like: str = "train", size: int | None = None,
                exclude: set[str] | None = None, max_candidates: int = 1_000_000) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (x, y, info) with `per_cell` mazes for each difficulty cell of the split `like`.

    With `size`, draw `per_cell` mazes of this side in total and keep their natural difficulty, as in the
    larger-grid tests. `like` is then ignored.
    `purpose` names the random stream, so the same name always gives the same mazes. Topologies of
    every frozen split and of `exclude` are rejected. `exclude` receives the accepted topologies.
    """
    if per_cell < 1:
        raise ValueError("per_cell must be positive")
    metadata = json.loads((data_root / "dataset.json").read_text())
    config, natural = metadata["config"], size is not None
    left = {"natural": per_cell} if natural else dict.fromkeys(metadata["splits"][like]["cell_counts"], per_cell)
    size = size or config["raster_size"]
    seen = exclude if exclude is not None else set()
    for split in metadata["splits"]:
        seen.update(row["canonical_topology_sha256"] for row in read_manifest(data_root / f"{split}.csv"))
    xs, ys = [], []
    for index in range(max_candidates):
        if not any(left.values()):
            break
        walls = generate_maze(size, "wilson", _seed("fresh-topology", purpose, index))
        start, goal = sample_endpoints(size, _seed("fresh-endpoints", purpose, index))
        forward = solve_bfs(walls, start, goal)
        extra = min(forward.extra, solve_bfs(walls, goal, start).extra)
        cell = "natural" if natural else "-".join(BANDS[sum(value >= cut for cut in cuts)] for value, cuts in
                        ((forward.length, config["l_cutoffs"]), (extra, config["e_cutoffs"])))
        if not left.get(cell):
            continue
        topology = canonical_topology(walls)
        if topology in seen:
            continue
        seen.add(topology)
        left[cell] -= 1
        x = np.zeros((3, size, size), np.uint8)
        x[0], x[1][start], x[2][goal] = walls, 1, 1
        xs.append(x)
        ys.append(path_mask(size, forward.path)[None].astype(np.uint8))
    if any(left.values()):
        raise RuntimeError(f"Candidate budget exhausted with {left} mazes missing")
    x, y = np.stack(xs), np.stack(ys)
    info = {"purpose": purpose, "like": None if natural else like, "per_cell": per_cell, "n": len(x), "x_sha256": array_digest(x)}
    return torch.from_numpy(x).float(), torch.from_numpy(y).float(), info
