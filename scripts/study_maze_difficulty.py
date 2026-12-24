"""Run the CPU-only, topology-generator sensitivity study for difficulty (L, E)."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

from src.data.maze import (
    GENERATORS, features, generate_maze, path_mask, sample_endpoints,
    solve_bfs, validate_perfect_maze,
)
from src.revision import git_commit_sha

COLORS = {"dfs": "#2865a5", "prim": "#c5671d", "wilson": "#258064"}


def derived_seed(*parts: str | int) -> int:
    payload = ":".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def generate_dataset(sizes, seeds, samples, output):
    rows = []
    for size in sizes:
        count = len(GENERATORS) * len(seeds) * samples
        x = np.zeros((count, 3, size, size), dtype=np.uint8)
        y = np.zeros((count, 1, size, size), dtype=np.uint8)
        index = 0
        for generator in GENERATORS:
            for seed in seeds:
                for sample in range(samples):
                    topology_seed = derived_seed("topology", size, generator, seed, sample)
                    endpoint_seed = derived_seed("endpoints", size, seed, sample)
                    walls = generate_maze(size, generator, topology_seed)
                    start, goal = sample_endpoints(size, endpoint_seed)
                    solution = solve_bfs(walls, start, goal)
                    validate_perfect_maze(walls, solution, start, goal)
                    x[index, 0] = walls
                    x[index, 1, start[0], start[1]] = 1
                    x[index, 2, goal[0], goal[1]] = 1
                    y[index, 0] = path_mask(size, solution.path)
                    rows.append({
                        "id": f"{size}-{generator}-{seed}-{sample}",
                        "size": size, "generator": generator, "replicate_seed": seed,
                        "sample": sample, "topology_seed": topology_seed,
                        "endpoint_seed": endpoint_seed, "array_index": index,
                        "topology_sha256": hashlib.sha256(walls.tobytes()).hexdigest(),
                        "start_row": start[0], "start_col": start[1],
                        "goal_row": goal[0], "goal_col": goal[1],
                        **features(walls, solution),
                    })
                    index += 1
        np.savez_compressed(output / f"mazes_{size}.npz", x=x, y=y)
        print(f"Raster {size}x{size}: {count} validated samples", flush=True)
    write_csv(output / "manifest.csv", rows)
    return rows


def select(rows, size, generator):
    return [row for row in rows if row["size"] == size and row["generator"] == generator]


def values(rows, key):
    return np.array([row[key] for row in rows])


def quantiles(rows, key):
    return [round(float(v), 2) for v in np.quantile(values(rows, key), [0.1, 0.5, 0.9])]


def summarize(rows):
    result = {"n": len(rows), "unique_topologies": len({r["topology_sha256"] for r in rows})}
    for key in ("L", "E", "W", "path_junctions", "dead_ends", "manhattan"):
        for label, quantile in zip(("p10", "median", "p90"), quantiles(rows, key)):
            result[f"{key}_{label}"] = quantile
    lengths, extra = values(rows, "L"), values(rows, "E")
    result["pearson_L_E"] = round(float(np.corrcoef(lengths, extra)[0, 1]), 4) if lengths.std() and extra.std() else None
    return result


def compare(rows, sizes):
    comparisons = {"cross_size_independent_pairs": [], "fixed_length_15x15": []}
    if 9 in sizes and 15 in sizes:
        for generator in GENERATORS:
            smaller, larger = select(rows, 9, generator), select(rows, 15, generator)
            l_greater = values(smaller, "L")[:, None] > values(larger, "L")[None, :]
            e_greater = values(smaller, "E")[:, None] > values(larger, "E")[None, :]
            comparisons["cross_size_independent_pairs"].append({
                "generator": generator, "smaller_size": 9, "larger_size": 15,
                "n_pairs": int(l_greater.size),
                "p_smaller_L_greater": float(l_greater.mean()),
                "p_smaller_L_and_E_greater": float((l_greater & e_greater).mean()),
            })
    if 15 in sizes:
        for generator in GENERATORS:
            matched = [row for row in select(rows, 15, generator) if row["L"] == 20]
            if matched:
                comparisons["fixed_length_15x15"].append({
                    "generator": generator, "L": 20, "n": len(matched),
                    "E_p10_median_p90": quantiles(matched, "E"),
                    "E_min": min(row["E"] for row in matched),
                    "E_max": max(row["E"] for row in matched),
                })
    return comparisons


def plot_distributions(rows, sizes, destination):
    fig, axes = plt.subplots((len(sizes) + 1) // 2, 2, figsize=(11, 4.5 * ((len(sizes) + 1) // 2)), squeeze=False)
    for size, ax in zip(sizes, axes.flat):
        for generator in GENERATORS:
            group = select(rows, size, generator)
            ax.scatter(values(group, "L"), values(group, "E"), color=COLORS[generator],
                       s=9, alpha=0.18, edgecolors="none")
            ax.scatter(np.median(values(group, "L")), np.median(values(group, "E")),
                       color=COLORS[generator], marker="D", s=65, edgecolors="white", linewidth=0.9)
        ax.set(title=f"Raster {size} × {size}", xlabel="L · shortest path (edges)",
               ylabel="E · off-path exploration (cells)")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(sizes):]:
        ax.set_visible(False)
    legend = [Line2D([0], [0], color=COLORS[g], marker="o", linestyle="", label=g.upper()) for g in GENERATORS]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncols=3, frameon=False)
    fig.suptitle("Maze difficulty by generator", y=0.995, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(destination / "difficulty_scatter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for key, title, ax in zip(("L", "E"), ("Shortest-path length L", "Off-path exploration E"), axes):
        for generator in GENERATORS:
            lower, middle, upper = np.array([quantiles(select(rows, size, generator), key) for size in sizes]).T
            ax.plot(sizes, middle, "o-", color=COLORS[generator], label=generator.upper())
            ax.fill_between(sizes, lower, upper, color=COLORS[generator], alpha=0.13)
        ax.set(title=title, xlabel="Raster side (cells)", ylabel="Edges" if key == "L" else "Cells", xticks=sizes)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Median and 10th–90th percentile by raster size", fontsize=15, fontweight="bold")
    fig.savefig(destination / "difficulty_quantiles.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_matched_examples(rows, destination):
    matched = [row for row in rows if row["size"] == 15 and row["generator"] == "wilson" and row["L"] == 20]
    if len(matched) < 2:
        return []
    matched.sort(key=lambda r: r["E"])
    low, high = np.quantile(values(matched, "E"), [0.1, 0.9])
    examples = [min(matched, key=lambda r: abs(r["E"] - target)) for target in (low, high)]
    palette = ListedColormap(["#253243", "#f5f3ef", "#eaa15d", "#508abd", "#24a36a", "#b94456"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))
    for ax, row in zip(axes, examples):
        walls = generate_maze(15, "wilson", row["topology_seed"])
        start = row["start_row"], row["start_col"]
        goal = row["goal_row"], row["goal_col"]
        solution = solve_bfs(walls, start, goal)
        raster = (~walls).astype(int)
        for cell, distance in solution.distances.items():
            if distance < solution.length:
                raster[cell] = 2
        raster[path_mask(15, solution.path)] = 3
        raster[start], raster[goal] = 4, 5
        ax.imshow(raster, cmap=palette, interpolation="nearest", vmin=0, vmax=5)
        ax.set_title(f"L = {row['L']}   E = {row['E']}\n{row['id']}", fontsize=12)
        ax.set_axis_off()
    labels = ("Wall", "Unexpanded", "Off-path explored", "Optimal route", "Start", "Goal")
    handles = [Line2D([0], [0], marker="s", markersize=9, linestyle="", color=c, label=label)
               for c, label in zip(palette.colors, labels)]
    fig.legend(handles=handles, loc="lower center", ncols=6, frameon=False, fontsize=9)
    fig.suptitle("Two Wilson mazes with the same optimal path length", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(destination / "matched_mazes.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return [{k: row[k] for k in ("id", "L", "E", "W", "topology_seed", "endpoint_seed")} for row in examples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[9, 15, 21, 31])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--samples-per-seed", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("outputs/maze_difficulty"))
    parser.add_argument("--report", type=Path, default=Path("reports/maze_difficulty"))
    args = parser.parse_args()
    if (args.samples_per_seed < 1 or len(set(args.sizes)) != len(args.sizes)
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Use positive sample count and distinct sizes/seeds")
    revision = git_commit_sha(required=True)  # fail before writing outputs without provenance
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    rows = generate_dataset(args.sizes, args.seeds, args.samples_per_seed, args.output)
    generation_sec = perf_counter() - started
    summaries, replicates = [], []
    for size in args.sizes:
        for generator in GENERATORS:
            group = select(rows, size, generator)
            summaries.append({"size": size, "generator": generator, **summarize(group)})
            for seed in args.seeds:
                subset = [row for row in group if row["replicate_seed"] == seed]
                replicates.append({"size": size, "generator": generator, "seed": seed, **summarize(subset)})
    write_csv(args.report / "summary.csv", summaries)
    write_csv(args.report / "replicate_summary.csv", replicates)
    comparisons = compare(rows, args.sizes)
    comparisons["matched_examples"] = plot_matched_examples(rows, args.report)
    write_json(args.report / "comparisons.json", comparisons)
    plot_distributions(rows, args.sizes, args.report)
    files = [args.output / "manifest.csv", *(args.output / f"mazes_{s}.npz" for s in args.sizes)]
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root / "src/data/maze.py"]
    metadata = {
        "sizes": args.sizes, "generators": list(GENERATORS), "replicate_seeds": args.seeds,
        "samples_per_generator_size_seed": args.samples_per_seed, "samples": len(rows),
        "device": "CPU", "python": platform.python_version(), "numpy": np.__version__,
        "matplotlib": matplotlib.__version__, "platform": platform.platform(),
        "git_base": revision,
        "source_sha256": {str(p.relative_to(root)): sha256(p) for p in sources},
        "dataset_sha256": {p.name: sha256(p) for p in files},
        "generation_seconds": round(generation_sec, 3),
        "total_seconds": round(perf_counter() - started, 3),
    }
    write_json(args.report / "run_metadata.json", metadata)
    print(f"Finished {len(rows)} validated mazes in {metadata['total_seconds']:.2f}s")


if __name__ == "__main__":
    main()
