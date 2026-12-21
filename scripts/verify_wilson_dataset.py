"""Verify the frozen dataset, every archived maze label and split isolation."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.build_wilson_dataset import SPLIT_CELLS, calibration_info, canonical_topology_sha256, classify_difficulty
from scripts.study_maze_difficulty import sha256
from src.data.maze import features, path_mask, solve_bfs, validate_perfect_maze


def verify_dataset(root: Path, calibration_dir: Path) -> dict:
    metadata = json.loads((root / "dataset.json").read_text())
    config = metadata["config"]
    _, excluded, calibration = calibration_info(config, calibration_dir)
    if calibration != metadata["calibration"]:
        raise ValueError("Exploratory source differs from the frozen dataset metadata")
    for name, expected in metadata["files_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    expected_id = hashlib.sha256(json.dumps({"config": config, "files": metadata["files_sha256"]}, sort_keys=True).encode()).hexdigest()
    if expected_id != metadata["dataset_id"]:
        raise ValueError("Dataset ID mismatch")
    size = config["raster_size"]
    seen = set()
    ids = set()
    for split, allowed_cells in SPLIT_CELLS.items():
        with (root / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        with np.load(root / f"{split}.npz", allow_pickle=False) as archive:
            x, y = archive["x"], archive["y"]
        n = len(rows)
        if (x.shape != (n, 3, size, size) or y.shape != (n, 1, size, size)
                or x.dtype != np.uint8 or y.dtype != np.uint8
                or x.max() > 1 or y.max() > 1):
            raise ValueError(f"Invalid binary tensor archive: {split}")
        expected_counts = {cell: config["samples_per_cell"][split] for cell in allowed_cells}
        if Counter(r["difficulty_cell"] for r in rows) != expected_counts:
            raise ValueError(f"Unbalanced or unexpected difficulty quotas: {split}")
        for index, row in enumerate(rows):
            walls = x[index, 0].astype(bool)
            start = int(row["start_row"]), int(row["start_col"])
            goal = int(row["goal_row"]), int(row["goal_col"])
            canonical = canonical_topology_sha256(walls)
            if (row["id"] in ids or canonical in seen or canonical in excluded
                    or canonical != row["canonical_topology_sha256"]
                    or hashlib.sha256(walls.tobytes()).hexdigest() != row["topology_sha256"]):
                raise ValueError(f"Duplicate, contaminated or incorrect topology: {row['id']}")
            seen.add(canonical)
            ids.add(row["id"])
            if (row["split"] != split or int(row["array_index"]) != index
                    or x[index, 1].sum() != 1 or x[index, 2].sum() != 1
                    or x[index, 1, start[0], start[1]] != 1 or x[index, 2, goal[0], goal[1]] != 1):
                raise ValueError(f"Incorrect split, index or endpoint marks: {row['id']}")
            solution = solve_bfs(walls, start, goal)
            validate_perfect_maze(walls, solution, start, goal)
            if not np.array_equal(y[index, 0], path_mask(size, solution.path)):
                raise ValueError(f"Incorrect optimal target: {row['id']}")
            measured = features(walls, solution)
            if any(float(row[key]) != value for key, value in measured.items()):
                raise ValueError(f"Incorrect difficulty or metadata: {row['id']}")
            cell = classify_difficulty(solution.length, solution.extra, config["l_cutoffs"], config["e_cutoffs"])
            if cell != row["difficulty_cell"]:
                raise ValueError(f"Incorrect difficulty cell: {row['id']}")
        if metadata["splits"][split]["n"] != n or metadata["splits"][split]["positive_pixels"] != int(y.sum()):
            raise ValueError(f"Split summary does not match the stored labels: {split}")
        print(f"Verified {split}: {n} maze inputs, optimal paths and unique topologies", flush=True)
    if len(seen) != metadata["accepted"]:
        raise ValueError("Total dataset size mismatch")
    return {"dataset_id": metadata["dataset_id"], "verified_samples": len(seen),
            "unique_topologies_up_to_square_symmetries": len(seen), "overlap_with_calibration": 0,
            "all_checksums_match": True, "all_bfs_targets_match": True, "all_stratum_quotas_match": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/wilson_v1"))
    parser.add_argument("--calibration", type=Path, default=Path("outputs/maze_difficulty"))
    parser.add_argument("--report", type=Path, default=Path("reports/wilson_v1/verification.json"))
    args = parser.parse_args()
    verification = verify_dataset(args.dataset, args.calibration)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(verification, indent=2) + "\n")
    print(f"Verified all {verification['verified_samples']} samples; no topology leakage.")


if __name__ == "__main__":
    main()
