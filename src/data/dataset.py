"""PyTorch access to an immutable, pre-generated maze dataset split."""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MazeDataset(Dataset):
    """Return (float32 input, float32 path mask, metadata) per maze instance.

    Set per_cell_limit for a deterministic balanced subset of a split.
    """

    def __init__(self, root: str | Path, split: str, per_cell_limit: int | None = None):
        root = Path(root)
        metadata = json.loads((root / "dataset.json").read_text())
        if split not in metadata["splits"]:
            raise ValueError(f"Unknown dataset split: {split}")
        if per_cell_limit is not None and per_cell_limit < 1:
            raise ValueError("per_cell_limit must be positive")
        with (root / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        with np.load(root / f"{split}.npz", allow_pickle=False) as archive:
            self.x = archive["x"]
            self.y = archive["y"]
        n = metadata["splits"][split]["n"]
        size = metadata["splits"][split]["x_shape"][-1]
        if (len(rows) != n or self.x.shape != (n, 3, size, size)
                or self.y.shape != (n, 1, size, size)
                or self.x.dtype != np.uint8 or self.y.dtype != np.uint8
                or any(int(row["array_index"]) != i for i, row in enumerate(rows))):
            raise ValueError("Dataset manifest and tensor archive disagree")
        self.rows = rows
        if per_cell_limit is not None:
            counts = Counter(row["difficulty_cell"] for row in rows)
            if any(count < per_cell_limit for count in counts.values()):
                raise ValueError("per_cell_limit exceeds the available samples in a cell")
            seen = Counter()
            self.rows = []
            for row in rows:
                cell = row["difficulty_cell"]
                if seen[cell] < per_cell_limit:
                    self.rows.append(row)
                    seen[cell] += 1
        self.dataset_id = metadata["dataset_id"]
        self.split = split

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index].copy()
        array_index = int(row["array_index"])
        # Seeds are deliberately kept as decimal strings: uint64 may exceed
        # PyTorch's signed int64 range when the DataLoader collates metadata.
        for key in ("L", "E", "W", "E_sg", "E_gs", "W_gs", "E_min", "E_max", "E_bi", "D", "half_L",
                    "free_cells", "manhattan", "turns", "path_junctions",
                    "dead_ends", "start_degree", "goal_degree", "start_row", "start_col",
                    "goal_row", "goal_col", "array_index", "candidate_index", "size"):
            if key in row:
                row[key] = int(row[key])
        row["detour_ratio"] = float(row["detour_ratio"])
        x = torch.from_numpy(self.x[array_index]).to(torch.float32)
        y = torch.from_numpy(self.y[array_index]).to(torch.float32)
        return x, y, row
