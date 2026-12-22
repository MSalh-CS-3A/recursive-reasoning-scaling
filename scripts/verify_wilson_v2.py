"""Audit Wilson v2 content, orientations, matched contrasts and split isolation."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.build_wilson_dataset import SPLIT_CELLS, canonical_topology_sha256
from scripts.build_wilson_v2 import calibration_v2, cell_for, matched_contrasts, size_splits, split_summary
from scripts.study_maze_difficulty import sha256, write_json
from src.data.difficulty import symmetric_difficulty
from src.data.identity import dataset_identity, manifest_digest, read_manifest, split_content_digest
from src.data.maze import features, path_mask, solve_bfs, validate_perfect_maze


def validate_matches(matches: list[dict], config: dict) -> dict:
    groups = defaultdict(list)
    seen = set()
    for row in matches:
        key = row["comparison"], row["id"]
        if key in seen or not row["split"].startswith("test"):
            raise ValueError("Matched contrast repeats a sample or uses training data")
        seen.add(key)
        groups[row["comparison"], row["match_id"]].append(row)
    counts = Counter()
    for (name, _), group in groups.items():
        if name == "vary_size_at_exact_L_E":
            expected_levels = {str(config["raster_size"]), *(str(size) for size, _ in size_splits(config).values())}
            fixed = ("L", "E_min")
        else:
            expected_levels = {"low", "medium", "high"}
            fixed = ("L",) if name.startswith("vary_E_") else ("E_min",)
        if len(group) != len(expected_levels) or {str(row["level"]) for row in group} != expected_levels:
            raise ValueError(f"Incomplete exact-match group: {name}")
        if any(len({int(row[key]) for row in group}) != 1 for key in fixed):
            raise ValueError(f"Difficulty matching constraint violated: {name}")
        counts[name] += 1
    return dict(sorted(counts.items()))


def verify_dataset_v2(root: Path, calibration_dir: Path) -> dict:
    metadata = json.loads((root / "dataset.json").read_text())
    config = metadata["config"]
    excluded, calibration = calibration_v2(config, calibration_dir)
    if calibration != metadata["calibration"]:
        raise ValueError("Exploratory content differs from frozen calibration")
    sizes = {split: (config["raster_size"], len(cells) * config["samples_per_cell"][split])
             for split, cells in SPLIT_CELLS.items()}
    sizes.update(size_splits(config))
    if set(sizes) != set(metadata["splits"]):
        raise ValueError("Unexpected split metadata")
    seen, ids = set(), set()
    manifests, content = {}, {}
    for split, (size, n) in sizes.items():
        rows = read_manifest(root / f"{split}.csv")
        with np.load(root / f"{split}.npz", allow_pickle=False) as archive:
            x, y = archive["x"], archive["y"]
        if (len(rows) != n or x.shape != (n, 3, size, size) or y.shape != (n, 1, size, size)
                or x.dtype != np.uint8 or y.dtype != np.uint8 or x.max() > 1 or y.max() > 1):
            raise ValueError(f"Invalid binary archive: {split}")
        if split in SPLIT_CELLS:
            expected = {cell: config["samples_per_cell"][split] for cell in SPLIT_CELLS[split]}
            if Counter(r["difficulty_cell"] for r in rows) != expected:
                raise ValueError(f"Difficulty quotas mismatch: {split}")
        for i, row in enumerate(rows):
            walls = x[i, 0].astype(bool)
            start = int(row["start_row"]), int(row["start_col"])
            goal = int(row["goal_row"]), int(row["goal_col"])
            canonical = canonical_topology_sha256(walls)
            if (canonical in seen or canonical in excluded or row["id"] in ids
                    or canonical != row["canonical_topology_sha256"]
                    or hashlib.sha256(walls.tobytes()).hexdigest() != row["topology_sha256"]):
                raise ValueError(f"Duplicate or contaminated topology: {row['id']}")
            seen.add(canonical)
            ids.add(row["id"])
            if (row["split"] != split or int(row["size"]) != size or int(row["array_index"]) != i
                    or x[i, 1].sum() != 1 or x[i, 2].sum() != 1
                    or x[i, 1, start[0], start[1]] != 1 or x[i, 2, goal[0], goal[1]] != 1):
                raise ValueError(f"Incorrect split, index or endpoints: {row['id']}")
            forward, reverse = solve_bfs(walls, start, goal), solve_bfs(walls, goal, start)
            validate_perfect_maze(walls, forward, start, goal)
            if not np.array_equal(y[i, 0], path_mask(size, forward.path)):
                raise ValueError(f"Incorrect optimal BFS label: {row['id']}")
            direct = symmetric_difficulty(forward, reverse)
            swapped = symmetric_difficulty(reverse, forward)
            if any(direct[k] != swapped[k] for k in ("E_min", "E_max", "E_bi", "D", "half_L")):
                raise ValueError(f"Difficulty changed after swapping endpoints: {row['id']}")
            actual = {**features(walls, forward), **direct}
            if any(float(row[key]) != value for key, value in actual.items()):
                raise ValueError(f"Mismatch in computed metadata: {row['id']}")
            cell = cell_for(config, forward.length, direct["E_min"])
            if (cell != row["difficulty_cell"] or cell.split("-") != [row["l_band"], row["e_band"]]):
                raise ValueError(f"Incorrect symmetric difficulty classification: {row['id']}")
        if split_summary(rows, x, y) != metadata["splits"][split]:
            raise ValueError(f"Split summary mismatch: {split}")
        content[split] = split_content_digest(rows, x, y)
        manifests[split] = rows
        print(f"Verified {split}: {n} samples, {size}x{size}", flush=True)
    matches = read_manifest(root / "matched_comparisons.csv")
    expected_matches = matched_contrasts(manifests, config)
    if manifest_digest(matches) != manifest_digest(expected_matches):
        raise ValueError("Matched manifest differs from deterministic exact-value matching")
    match_counts = validate_matches(matches, config)
    content["matched_comparisons"] = manifest_digest(matches)
    if content != metadata["content_sha256"] or dataset_identity(config, content) != metadata["dataset_id"]:
        raise ValueError("Canonical dataset content or identity mismatch")
    if len(seen) != metadata["accepted"]:
        raise ValueError("Dataset total mismatch")
    different_files = [name for name, expected in metadata["files_sha256"].items() if sha256(root / name) != expected]
    return {"dataset_id": metadata["dataset_id"], "verified_samples": len(seen),
            "unique_topologies_up_to_square_symmetries": len(seen), "overlap_with_calibration": 0,
            "all_bfs_targets_match": True, "all_symmetric_metrics_invariant": True,
            "all_canonical_content_hashes_match": True, "archive_file_checksums_match": not different_files,
            "different_physical_files": different_files, "matched_groups": match_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/wilson_v2"))
    parser.add_argument("--calibration", type=Path, default=Path("outputs/maze_difficulty"))
    parser.add_argument("--report", type=Path, default=Path("reports/wilson_v2/verification.json"))
    args = parser.parse_args()
    result = verify_dataset_v2(args.dataset, args.calibration)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, result)
    print(f"Verified {result['verified_samples']} symmetric maze instances and their matched contrasts")


if __name__ == "__main__":
    main()
