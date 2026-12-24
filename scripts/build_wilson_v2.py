"""Build Wilson v2: symmetric difficulty, matched contrasts and size OOD tests."""

import argparse
import hashlib
import platform
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scripts.build_wilson_dataset import BANDS, CELLS, SPLIT_CELLS, canonical_topology_sha256, checked_config, classify_difficulty, split_slots
from scripts.study_maze_difficulty import derived_seed, sha256, write_csv, write_json
from src.data.difficulty import symmetric_difficulty
from src.data.identity import dataset_identity, manifest_digest, read_manifest, split_content_digest
from src.data.maze import features, generate_maze, path_mask, sample_endpoints, solve_bfs, validate_perfect_maze
from src.revision import git_commit_sha


def cell_for(config: dict, length: int, emin: int) -> str:
    return classify_difficulty(length, emin, config["l_cutoffs"], config["e_cutoffs"])


def size_splits(config: dict) -> dict[str, tuple[int, int]]:
    return {f"test_size_{size}": (int(size), int(n)) for size, n in config["size_test_samples"].items()}


def calibration_v2(config: dict, directory: Path) -> tuple[set[str], dict]:
    """Recompute symmetric metrics on the original exploratory draws; exclude their topologies."""
    all_rows = read_manifest(directory / "manifest.csv")
    sizes = [config["raster_size"], *(size for size, _ in size_splits(config).values())]
    excluded, sources = set(), {}
    cells = Counter()
    calibration_metrics = []
    for size in sizes:
        rows = [row for row in all_rows if int(row["size"]) == size]
        with np.load(directory / f"mazes_{size}.npz", allow_pickle=False) as archive:
            x, y = archive["x"], archive["y"]
        if x.shape != (len(rows), 3, size, size) or y.shape != (len(rows), 1, size, size):
            raise ValueError("Exploratory archive and manifest disagree")
        sources[str(size)] = split_content_digest(rows, x, y)
        for index, row in enumerate(rows):
            walls = x[index, 0].astype(bool)
            if (int(row["array_index"]) != index
                    or hashlib.sha256(walls.tobytes()).hexdigest() != row["topology_sha256"]):
                raise ValueError("Exploratory topology hash mismatch")
            excluded.add(canonical_topology_sha256(walls))
            if size != config["raster_size"] or row["generator"] != "wilson":
                continue
            start = int(row["start_row"]), int(row["start_col"])
            goal = int(row["goal_row"]), int(row["goal_col"])
            forward, reverse = solve_bfs(walls, start, goal), solve_bfs(walls, goal, start)
            if not np.array_equal(y[index, 0], path_mask(size, forward.path)):
                raise ValueError("Exploratory BFS label mismatch")
            sym = symmetric_difficulty(forward, reverse)
            cells[cell_for(config, forward.length, sym["E_min"])] += 1
            calibration_metrics.append([forward.length, sym["E_sg"], sym["E_min"], sym["E_bi"], sym["D"]])
    if not all(cells[cell] for cell in CELLS):
        raise ValueError("Every fixed-size difficulty cell must have exploratory support")
    sample = np.array(calibration_metrics)
    info = {"source_content_sha256": sources, "excluded_canonical_topologies": len(excluded),
            "wilson_samples": len(sample), "counts_per_cell": {c: cells[c] for c in CELLS},
            "quantiles": {key: np.quantile(sample[:, i], [.1, .5, .9]).tolist()
                          for i, key in enumerate(("L", "E_sg", "E_min", "E_bi", "D"))},
            "correlation_L_E_min": float(np.corrcoef(sample[:, 0], sample[:, 2])[0, 1])}
    return excluded, info


def matched_contrasts(manifests: dict, config: dict) -> list[dict]:
    """Freeze balanced exact-value triplets using only held-out input descriptors."""
    fixed_tests = [row for split in SPLIT_CELLS if split.startswith("test") for row in manifests[split]]
    output = []

    def match(name, groups, match_keys):
        by_level = {}
        for level, rows in groups.items():
            by_value = defaultdict(list)
            for row in rows:
                by_value[tuple(int(row[key]) for key in match_keys)].append(row)
            by_level[level] = by_value
        common = set.intersection(*(set(values) for values in by_level.values()))
        for value in sorted(common):
            n = min(len(values[value]) for values in by_level.values())
            for index in range(n):
                match_id = f"{name}:{'-'.join(map(str, value))}:{index}"
                for level, values in by_level.items():
                    row = values[value][index]
                    output.append({"comparison": name, "match_id": match_id, "level": level,
                                   "split": row["split"], "id": row["id"], "size": row["size"],
                                   "L": row["L"], "E_min": row["E_min"]})

    for band in BANDS:
        match(f"vary_E_at_{band}_L", {e: [r for r in fixed_tests if r["l_band"] == band and r["e_band"] == e]
                                     for e in BANDS}, ("L",))
        match(f"vary_L_at_{band}_E", {length_band: [r for r in fixed_tests if r["e_band"] == band and r["l_band"] == length_band]
                                     for length_band in BANDS}, ("E_min",))
    groups = {str(config["raster_size"]): fixed_tests}
    groups.update({str(size): manifests[split] for split, (size, _) in size_splits(config).items()})
    if len(groups) > 1:
        match("vary_size_at_exact_L_E", groups, ("L", "E_min"))
    return output


def generate_splits(config, excluded):
    base = config["raster_size"]
    sizes = size_splits(config)
    specs = {split: (base, len(cells) * config["samples_per_cell"][split]) for split, cells in SPLIT_CELLS.items()}
    specs.update(sizes)
    arrays = {split: (np.zeros((n, 3, size, size), np.uint8), np.zeros((n, 1, size, size), np.uint8))
              for split, (size, n) in specs.items()}
    manifests = {split: [] for split in specs}
    slots = split_slots(config)
    seen = set()
    diagnostics = {}
    streams = [(base, None, sum(n for size, n in specs.values() if size == base))]
    streams.extend((size, split, n) for split, (size, n) in sizes.items())
    for size, size_split, target in streams:
        accepted = 0
        rejected = Counter()
        proposals = Counter()
        for index in range(config["max_candidates"]):
            topology_seed = derived_seed("wilson-topology-v2", config["seed"], size, index)
            endpoint_seed = derived_seed("wilson-endpoints-v2", config["seed"], size, index)
            walls = generate_maze(size, "wilson", topology_seed)
            start, goal = sample_endpoints(size, endpoint_seed)
            forward, reverse = solve_bfs(walls, start, goal), solve_bfs(walls, goal, start)
            cell = cell_for(config, forward.length, min(forward.extra, reverse.extra))
            proposals[cell] += 1
            if size_split is None and not slots[cell]:
                rejected["full_quota"] += 1
                continue
            canonical = canonical_topology_sha256(walls)
            if canonical in excluded or canonical in seen:
                rejected["calibration_overlap" if canonical in excluded else "duplicate"] += 1
                continue
            validate_perfect_maze(walls, forward, start, goal)
            sym = symmetric_difficulty(forward, reverse)
            split = size_split if size_split is not None else slots[cell].pop()
            seen.add(canonical)
            x, y = arrays[split]
            i = len(manifests[split])
            x[i, 0] = walls
            x[i, 1, start[0], start[1]] = 1
            x[i, 2, goal[0], goal[1]] = 1
            y[i, 0] = path_mask(size, forward.path)
            l_band, e_band = cell.split("-")
            manifests[split].append({"id": f"{config['name']}-{size}-{index:07d}", "split": split,
                                     "array_index": i, "candidate_index": index, "size": size, "generator": "wilson",
                                     "topology_seed": topology_seed, "endpoint_seed": endpoint_seed,
                                     "topology_sha256": hashlib.sha256(walls.tobytes()).hexdigest(),
                                     "canonical_topology_sha256": canonical,
                                     "start_row": start[0], "start_col": start[1], "goal_row": goal[0], "goal_col": goal[1],
                                     "l_band": l_band, "e_band": e_band, "difficulty_cell": cell,
                                     **features(walls, forward), **sym})
            accepted += 1
            if accepted % 2500 == 0 or accepted == target:
                print(f"{size}x{size}: {accepted}/{target} accepted from {index + 1} candidates", flush=True)
            if accepted == target:
                break
        if accepted != target:
            raise RuntimeError(f"Candidate budget exhausted at size {size}; accepted {accepted}/{target}")
        diagnostics[str(size)] = {"candidates": sum(proposals.values()), "accepted": accepted,
                                  "rejections": dict(rejected), "candidate_counts_per_cell": dict(proposals)}
    return manifests, arrays, diagnostics


def split_summary(rows, x, y):
    positive = int(y.sum())
    free = int((x[:, 0] == 0).sum())
    return {"n": len(rows), "size": int(x.shape[-1]),
            "cell_counts": dict(sorted(Counter(r["difficulty_cell"] for r in rows).items())),
            "x_shape": list(x.shape), "y_shape": list(y.shape), "positive_pixels": positive,
            "total_pixels": int(y.size), "free_pixels": free, "wall_pixels": int(y.size) - free,
            "positive_pixel_fraction": positive / y.size, "positive_free_fraction": positive / free,
            "negative_to_positive_all": (int(y.size) - positive) / positive,
            "negative_to_positive_free": (free - positive) / positive,
            "quantiles": {key: np.quantile([int(r[key]) for r in rows], [.1, .5, .9]).tolist()
                          for key in ("L", "E_min", "E_sg", "E_gs", "E_bi", "D")}}


def build_dataset_v2(config: dict, calibration_dir: Path, destination: Path) -> dict:
    revision = git_commit_sha(required=True)  # fail before generating data without provenance
    checked_config(config)
    if config["difficulty_metric"] != "E_min" or any(size <= config["raster_size"] or size % 2 == 0 or n < 1
                                                       for size, n in size_splits(config).values()):
        raise ValueError("Use E_min and positive quotas for larger odd test sizes")
    if destination.exists():
        raise FileExistsError(f"Frozen dataset exists: {destination}; choose a new destination")
    started = perf_counter()
    excluded, calibration = calibration_v2(config, calibration_dir)
    manifests, arrays, diagnostics = generate_splits(config, excluded)
    matches = matched_contrasts(manifests, config)
    if not matches:
        raise ValueError("Expected matched held-out comparisons")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
        staging = Path(tmp)
        summaries, files, content = {}, {}, {}
        for split, rows in manifests.items():
            x, y = arrays[split]
            csv_path, npz_path = staging / f"{split}.csv", staging / f"{split}.npz"
            write_csv(csv_path, rows)
            np.savez_compressed(npz_path, x=x, y=y)
            files.update({csv_path.name: sha256(csv_path), npz_path.name: sha256(npz_path)})
            content[split] = split_content_digest(rows, x, y)
            summaries[split] = split_summary(rows, x, y)
        match_path = staging / "matched_comparisons.csv"
        write_csv(match_path, matches)
        files[match_path.name] = sha256(match_path)
        content["matched_comparisons"] = manifest_digest(matches)
        group_counts = Counter((r["comparison"], str(r["level"])) for r in matches)
        comparisons = {name: {level: count for (comparison, level), count in group_counts.items() if comparison == name}
                       for name in sorted({r["comparison"] for r in matches})}
        root = Path(__file__).resolve().parents[1]
        sources = [Path(__file__).resolve(), root / "src/data/maze.py", root / "src/data/difficulty.py",
                   root / "src/data/identity.py", root / "scripts/build_wilson_dataset.py", root / "scripts/study_maze_difficulty.py"]
        metadata = {"dataset_id": dataset_identity(config, content), "identity_schema": "wilson-content-v2",
                    "config": config, "calibration": calibration, "splits": summaries,
                    "content_sha256": content, "files_sha256": files, "comparisons": comparisons,
                    "generation_diagnostics": diagnostics, "accepted": sum(r["n"] for r in summaries.values()),
                    "total_seconds": round(perf_counter() - started, 3), "python": platform.python_version(),
                    "numpy": np.__version__, "device": "CPU",
                    "git_base": revision,
                    "source_sha256": {str(p.relative_to(root)): sha256(p) for p in sources}}
        write_json(staging / "dataset.json", metadata)
        if destination.exists():
            raise FileExistsError(f"Destination created concurrently: {destination}")
        staging.rename(destination)
    return metadata


def write_report(metadata, dataset, report):
    report.mkdir(parents=True, exist_ok=True)
    write_json(report / "dataset_summary.json", metadata)
    cells = []
    for split in metadata["splits"]:
        rows = read_manifest(dataset / f"{split}.csv")
        for cell in CELLS:
            group = [r for r in rows if r["difficulty_cell"] == cell]
            if group:
                cells.append({"split": split, "cell": cell, "n": len(group),
                              **{f"{key}_{label}": round(float(np.quantile([int(r[key]) for r in group], q)), 2)
                                 for key in ("L", "E_min", "E_bi", "D", "manhattan", "path_junctions")
                                 for label, q in (("p10", .1), ("median", .5), ("p90", .9))}})
    write_csv(report / "cell_summary.csv", cells)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), constrained_layout=True)
    pilot = np.array([metadata["calibration"]["counts_per_cell"][c] for c in CELLS]).reshape(3, 3)
    axes[0].imshow(pilot, cmap="Blues", vmin=0)
    train = np.array([metadata["splits"]["train"]["cell_counts"].get(c, 0) for c in CELLS]).reshape(3, 3)
    axes[1].imshow(train > 0, cmap=matplotlib.colors.ListedColormap(["#f8dfc1", "#d9e9f7"]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(pilot[i, j]), ha="center", va="center", fontsize=15,
                         color="white" if pilot[i, j] > pilot.max() * .55 else "#162b3c")
            cell = CELLS[i * 3 + j]
            test = sum(metadata["splits"][s]["cell_counts"].get(cell, 0) for s in SPLIT_CELLS if s.startswith("test"))
            val = metadata["splits"]["validation"]["cell_counts"].get(cell, 0)
            label = f"Train {train[i,j]:,}\nVal {val:,}\nID test {test:,}" if train[i,j] else f"OOD test\n{test:,}"
            axes[1].text(j, i, label, ha="center", va="center", fontsize=11, color="#27364a")
    l1, l2 = metadata["config"]["l_cutoffs"]
    e1, e2 = metadata["config"]["e_cutoffs"]
    for ax, title in zip(axes, ("Exploratory Wilson sample", "Frozen fixed-size quotas")):
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(3), [f"< {e1}", f"{e1}–{e2-1}", f"≥ {e2}"])
        ax.set_yticks(range(3), [f"< {l1}", f"{l1}–{l2-1}", f"≥ {l2}"])
        ax.set_xlabel("Symmetric extra work E_min")
        ax.set_ylabel("Optimal path length L")
        ax.tick_params(length=0)
    fig.suptitle("Wilson v2 — symmetric difficulty sampling", fontsize=15, fontweight="bold")
    fig.savefig(report / "difficulty_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/wilson_v2.yaml"))
    parser.add_argument("--calibration", type=Path, default=Path("outputs/maze_difficulty"))
    parser.add_argument("--output", type=Path, default=Path("data/wilson_v2"))
    parser.add_argument("--report", type=Path, default=Path("reports/wilson_v2"))
    args = parser.parse_args()
    metadata = build_dataset_v2(yaml.safe_load(args.config.read_text()), args.calibration, args.output)
    write_report(metadata, args.output, args.report)
    print(f"Frozen {metadata['accepted']} samples; content ID {metadata['dataset_id']}")


if __name__ == "__main__":
    main()
