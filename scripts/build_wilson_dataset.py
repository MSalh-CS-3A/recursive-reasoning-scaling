"""Prepare immutable, topology-disjoint Wilson mazes with a joint difficulty grid."""

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scripts.study_maze_difficulty import derived_seed, sha256, write_csv, write_json
from src.data.maze import features, generate_maze, path_mask, sample_endpoints, solve_bfs, validate_perfect_maze
from src.revision import git_commit_sha

BANDS = ("low", "medium", "high")
CELLS = tuple(f"{length_band}-{e}" for length_band in BANDS for e in BANDS)
SPLIT_CELLS = {
    "train": ("low-low", "low-medium", "medium-low", "medium-medium"),
    "validation": ("low-low", "low-medium", "medium-low", "medium-medium"),
    "test_id": ("low-low", "low-medium", "medium-low", "medium-medium"),
    "test_ood_l": ("high-low", "high-medium"),
    "test_ood_e": ("low-high", "medium-high"),
    "test_ood_le": ("high-high",),
}


def classify_difficulty(length: int, extra: int, l_cutoffs: list[int], e_cutoffs: list[int]) -> str:
    """Assign half-open absolute intervals on both axes."""
    l_band = BANDS[sum(length >= cutoff for cutoff in l_cutoffs)]
    e_band = BANDS[sum(extra >= cutoff for cutoff in e_cutoffs)]
    return f"{l_band}-{e_band}"


def canonical_topology_sha256(walls: np.ndarray) -> str:
    """Canonical hash under the eight rotations/reflections of a square."""
    walls = np.asarray(walls, dtype=bool)
    variants = []
    for rotations in range(4):
        rotated = np.rot90(walls, rotations)
        variants.extend((rotated.tobytes(), np.fliplr(rotated).tobytes()))
    return hashlib.sha256(min(variants)).hexdigest()


def checked_config(config: dict) -> None:
    size = config["raster_size"]
    if config["generator"] != "wilson" or size < 5 or size % 2 == 0:
        raise ValueError("Use Wilson on an odd raster of size at least 5")
    for key in ("l_cutoffs", "e_cutoffs"):
        cutoffs = config[key]
        if len(cutoffs) != 2 or not 0 < cutoffs[0] < cutoffs[1]:
            raise ValueError(f"{key} must contain two increasing positive cutoffs")
    quotas = config["samples_per_cell"]
    if set(quotas) != set(SPLIT_CELLS) or any(not isinstance(n, int) or n < 1 for n in quotas.values()):
        raise ValueError("Define a positive integer quota for each split")
    if config["max_candidates"] < sum(quotas[s] * len(cells) for s, cells in SPLIT_CELLS.items()):
        raise ValueError("max_candidates is smaller than the requested dataset")


def calibration_info(config: dict, directory: Path) -> tuple[Counter, set[str], dict]:
    """Use the prior exploratory distribution and exclude all its topologies at this size."""
    size = config["raster_size"]
    manifest = directory / "manifest.csv"
    archive = directory / f"mazes_{size}.npz"
    with manifest.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["size"]) == size]
    calibration_counts = Counter()
    exclusion = set()
    with np.load(archive, allow_pickle=False) as dataset:
        x = dataset["x"]
        if x.shape != (len(rows), 3, size, size):
            raise ValueError("Exploratory archive and manifest disagree")
        for i, row in enumerate(rows):
            walls = x[i, 0].astype(bool)
            if (int(row["array_index"]) != i
                    or hashlib.sha256(walls.tobytes()).hexdigest() != row["topology_sha256"]):
                raise ValueError("Exploratory sample hash mismatch")
            exclusion.add(canonical_topology_sha256(walls))
            if row["generator"] == "wilson":
                cell = classify_difficulty(int(row["L"]), int(row["E"]), config["l_cutoffs"], config["e_cutoffs"])
                calibration_counts[cell] += 1
    if not all(calibration_counts[cell] for cell in CELLS):
        raise ValueError("Every target difficulty cell must have exploratory support")
    info = {
        "wilson_samples": sum(calibration_counts.values()),
        "all_samples_at_size": len(rows), "excluded_canonical_topologies": len(exclusion),
        "manifest_sha256": sha256(manifest), "archive_sha256": sha256(archive),
        "counts_per_cell": {cell: calibration_counts[cell] for cell in CELLS},
    }
    return calibration_counts, exclusion, info


def split_slots(config: dict) -> dict[str, list[str]]:
    slots = {cell: [] for cell in CELLS}
    for split, cells in SPLIT_CELLS.items():
        for cell in cells:
            slots[cell].extend([split] * config["samples_per_cell"][split])
    for cell, assignments in slots.items():
        Random(derived_seed("wilson-assignment-v1", config["seed"], cell)).shuffle(assignments)
    return slots


def build_dataset(config: dict, calibration_dir: Path, destination: Path) -> dict:
    revision = git_commit_sha(required=True)  # fail before generating data without provenance
    checked_config(config)
    if destination.exists():
        raise FileExistsError(f"Frozen dataset already exists: {destination}; choose a new destination")
    started = perf_counter()
    _, excluded, calibration = calibration_info(config, calibration_dir)
    size = config["raster_size"]
    slots = split_slots(config)
    counts = {split: config["samples_per_cell"][split] * len(cells) for split, cells in SPLIT_CELLS.items()}
    total = sum(counts.values())
    arrays = {split: (
        np.zeros((n, 3, size, size), dtype=np.uint8), np.zeros((n, 1, size, size), dtype=np.uint8)
    ) for split, n in counts.items()}
    manifests = {split: [] for split in counts}
    seen = set()
    candidates = Counter()
    full = Counter()
    duplicates = Counter()
    calibration_overlap = Counter()
    accepted = 0
    for index in range(config["max_candidates"]):
        topology_seed = derived_seed("wilson-topology-v1", config["seed"], size, index)
        endpoint_seed = derived_seed("wilson-endpoints-v1", config["seed"], size, index)
        walls = generate_maze(size, "wilson", topology_seed)
        start, goal = sample_endpoints(size, endpoint_seed)
        solution = solve_bfs(walls, start, goal)
        cell = classify_difficulty(solution.length, solution.extra, config["l_cutoffs"], config["e_cutoffs"])
        candidates[cell] += 1
        if not slots[cell]:
            full[cell] += 1
            continue
        canonical = canonical_topology_sha256(walls)
        if canonical in excluded:
            calibration_overlap[cell] += 1
            continue
        if canonical in seen:
            duplicates[cell] += 1
            continue
        validate_perfect_maze(walls, solution, start, goal)
        split = slots[cell].pop()
        seen.add(canonical)
        x, y = arrays[split]
        row_index = len(manifests[split])
        x[row_index, 0] = walls
        x[row_index, 1, start[0], start[1]] = 1
        x[row_index, 2, goal[0], goal[1]] = 1
        y[row_index, 0] = path_mask(size, solution.path)
        l_band, e_band = cell.split("-")
        manifests[split].append({
            "id": f"{config['name']}-{index:07d}", "split": split, "array_index": row_index,
            "candidate_index": index, "size": size, "generator": "wilson",
            "topology_seed": topology_seed, "endpoint_seed": endpoint_seed,
            "topology_sha256": hashlib.sha256(walls.tobytes()).hexdigest(),
            "canonical_topology_sha256": canonical,
            "start_row": start[0], "start_col": start[1], "goal_row": goal[0], "goal_col": goal[1],
            "l_band": l_band, "e_band": e_band, "difficulty_cell": cell,
            **features(walls, solution),
        })
        accepted += 1
        if accepted % 2500 == 0 or accepted == total:
            print(f"Accepted {accepted}/{total} ({index + 1} candidates)", flush=True)
        if accepted == total:
            break
    if accepted != total:
        remaining = {cell: len(queue) for cell, queue in slots.items() if queue}
        raise RuntimeError(f"Candidate budget exhausted; missing quotas: {remaining}")
    elapsed_generation = perf_counter() - started

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
        staging = Path(tmp)
        summaries = {}
        files = {}
        for split, rows in manifests.items():
            x, y = arrays[split]
            assert len(rows) == counts[split] and x.shape[0] == len(rows)
            manifest_path = staging / f"{split}.csv"
            archive_path = staging / f"{split}.npz"
            write_csv(manifest_path, rows)
            np.savez_compressed(archive_path, x=x, y=y)
            files[manifest_path.name] = sha256(manifest_path)
            files[archive_path.name] = sha256(archive_path)
            positive_pixels = int(y.sum())
            all_pixels = int(y.size)
            summaries[split] = {
                "n": len(rows), "cell_counts": dict(sorted(Counter(r["difficulty_cell"] for r in rows).items())),
                "x_shape": list(x.shape), "y_shape": list(y.shape),
                "positive_pixels": positive_pixels, "total_pixels": all_pixels,
                "positive_pixel_fraction": positive_pixels / all_pixels,
            }
        dataset_id = hashlib.sha256(json.dumps({"config": config, "files": files}, sort_keys=True).encode()).hexdigest()
        root = Path(__file__).resolve().parents[1]
        sources = [Path(__file__).resolve(), root / "src/data/maze.py", root / "scripts/study_maze_difficulty.py"]
        metadata = {
            "dataset_id": dataset_id, "config": config, "calibration": calibration,
            "splits": summaries, "files_sha256": files,
            "candidates": sum(candidates.values()), "accepted": accepted,
            "generation_seconds": round(elapsed_generation, 3),
            "total_seconds": round(perf_counter() - started, 3),
            "python": platform.python_version(), "numpy": np.__version__,
            "git_base": revision,
            "source_sha256": {str(path.relative_to(root)): sha256(path) for path in sources},
            "candidate_counts_per_cell": {cell: candidates[cell] for cell in CELLS},
            "full_quota_rejections": {cell: full[cell] for cell in CELLS},
            "duplicate_rejections": {cell: duplicates[cell] for cell in CELLS},
            "calibration_overlap_rejections": {cell: calibration_overlap[cell] for cell in CELLS},
        }
        write_json(staging / "dataset.json", metadata)
        if destination.exists():
            raise FileExistsError(f"Destination was created concurrently: {destination}")
        staging.rename(destination)
    return metadata


def write_report(metadata: dict, output: Path, report: Path) -> None:
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "dataset_summary.json", metadata)
    cell_rows = []
    for split in SPLIT_CELLS:
        with (output / f"{split}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for cell in SPLIT_CELLS[split]:
            group = [r for r in rows if r["difficulty_cell"] == cell]
            cell_rows.append({"split": split, "cell": cell, "n": len(group),
                              **{f"{key}_{q}": round(float(np.quantile([int(r[key]) for r in group], p)), 2)
                                 for key in ("L", "E", "manhattan", "path_junctions")
                                 for q, p in (("p10", .1), ("median", .5), ("p90", .9))}})
    write_csv(report / "cell_summary.csv", cell_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), constrained_layout=True)
    pilot = np.array([metadata["calibration"]["counts_per_cell"][c] for c in CELLS]).reshape(3, 3)
    train = np.array([metadata["splits"]["train"]["cell_counts"].get(c, 0) for c in CELLS]).reshape(3, 3)
    test = np.array([sum(metadata["splits"][s]["cell_counts"].get(c, 0) for s in SPLIT_CELLS if s.startswith("test"))
                     for c in CELLS]).reshape(3, 3)
    axes[0].imshow(pilot, cmap="Blues", vmin=0)
    axes[1].imshow(train > 0, cmap=matplotlib.colors.ListedColormap(["#f8dfc1", "#d9e9f7"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(pilot[i, j]), ha="center", va="center", fontsize=16,
                         color="white" if pilot[i, j] > pilot.max() * .55 else "#19344e")
            label = f"Train {train[i, j]:,}\nTest {test[i, j]:,}" if train[i, j] else f"OOD test\n{test[i, j]:,}"
            axes[1].text(j, i, label, ha="center", va="center", fontsize=12, color="#27364a")
    axes[0].set_title("Exploratory Wilson sample (n = {:,})".format(pilot.sum()), fontweight="bold")
    axes[1].set_title("Frozen train / test quotas", fontweight="bold")
    l_cutoffs, e_cutoffs = metadata["config"]["l_cutoffs"], metadata["config"]["e_cutoffs"]
    for ax in axes:
        ax.set_xticks(range(3), [f"E < {e_cutoffs[0]}", f"{e_cutoffs[0]}–{e_cutoffs[1]-1}", f"E ≥ {e_cutoffs[1]}"])
        ax.set_yticks(range(3), [f"L < {l_cutoffs[0]}", f"{l_cutoffs[0]}–{l_cutoffs[1]-1}", f"L ≥ {l_cutoffs[1]}"])
        ax.set_xlabel("Off-path exploration E")
        ax.set_ylabel("Shortest-path length L")
        ax.tick_params(length=0)
    fig.suptitle("Wilson 15×15 — joint difficulty sampling", fontsize=15, fontweight="bold")
    fig.savefig(report / "difficulty_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/wilson_v1.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("outputs/maze_difficulty"))
    parser.add_argument("--output", type=Path, default=Path("data/wilson_v1"))
    parser.add_argument("--report", type=Path, default=Path("reports/wilson_v1"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    metadata = build_dataset(config, args.calibration, args.output)
    write_report(metadata, args.output, args.report)
    print(f"Dataset {config['name']} frozen: {metadata['accepted']} samples, ID {metadata['dataset_id'][:12]}")


if __name__ == "__main__":
    main()
