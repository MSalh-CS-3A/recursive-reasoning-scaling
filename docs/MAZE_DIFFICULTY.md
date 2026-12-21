# Maze difficulty: exploratory dataset study

This study addresses issue [#2](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues/2) before selecting training grid sizes or difficulty bands. It studies how the geometry of a maze and the choice of generator affect difficulty. The sample is reserved for exploratory analysis of the input distribution.

## Problem and units

A maze instance is a square binary wall raster with distinct start and goal cells. The graph has one vertex per traversable raster cell and an undirected unit-cost edge between orthogonally adjacent traversable cells. All distances below count raster steps (one edge per move).

The generator works on a logical square lattice of side `m = (size - 1) / 2`, with logical cells at odd raster coordinates. Each connection carves the intervening raster cell. For example, a 15 × 15 raster contains a 7 × 7 logical lattice, 49 logical cells, 48 carved connectors and 97 traversable raster cells. The exterior border is closed. An n × n raster and an n × n logical lattice have different dimensions.

We study perfect mazes: connected spanning trees of the logical lattice. Subdividing the edges into raster cells preserves connectivity and acyclicity, so every pair of traversable cells has a unique simple path.

## Operational definition of difficulty

Let `d(s, v)` be the shortest graph distance from the start `s` to a traversable cell `v`, and `g` be the goal. We use the following three quantities:

- `L = d(s, g)`: length of the unique optimal path in edges. The corresponding binary path label contains `L + 1` cells including both endpoints.
- `W = |{v : d(s, v) < L}|`: number of traversable cells expanded across all layers of a level-synchronous BFS strictly before the goal's layer. This includes the start and excludes the goal and every other cell in the same distance layer as the goal. Counting complete layers avoids dependence on neighbor-order tie-breaking.
- `E = W - L`: number of off-path cells in those layers. Exactly `L` cells of the optimal path have distance strictly less than `L`, so the subtraction counts only the off-path cells.

The difficulty is described by the pair `(L, E)`. `L` measures the depth of a one-cell-per-step propagation from the start, while `E` measures the additional exploration work for that BFS. A local neural network may benefit from additional iterations as these quantities increase. This is a hypothesis for future experiments.

For a perfect maze with `N` traversable cells, `0 ≤ E ≤ N - L - 1`. In particular, the two measures are mathematically constrained, so a rectangle in `(L, E)` space need not be feasible. `E` can change if the start and goal are reversed because it is specific to exploration from `s`. Off-path branches beyond the goal's BFS layer do not contribute to `E`; alternative algorithms (e.g. A* or bidirectional search) have different expansion costs.

Other measured descriptors are Manhattan distance, detour ratio (`L / Manhattan`), path turns, interior path junctions (degree ≥ 3), total dead ends (degree 1) and the degrees of both endpoints. These descriptors support analyses of residual effects of topology and endpoint selection.

## Generator comparison

Three standard tree-generation algorithms are implemented in `src/data/maze.py`:

| Generator | Algorithm | Expected structural bias before measurement |
|---|---|---|
| DFS | Randomized depth-first search/backtracking: from a random root, extend to a random unvisited neighbor until stuck, then backtrack. | Long corridors and paths; fewer branches. |
| Prim | Randomized frontier-edge version: from a random root, choose a random edge from the frontier, adding its unvisited endpoint. Stale frontier edges are discarded. | More branching and relatively short routes. |
| Wilson | Start with a random root, perform a loop-erased simple random walk from each remaining unvisited logical cell until it reaches the tree, and attach the walk. | Uniform sampling of the spanning trees of the fixed logical lattice. |

All three yield a tree over the same vertex set. Wilson offers a uniform-spanning-tree reference distribution for the lattice; geometry, the tree constraint, and the endpoint-sampling policy still restrict that distribution. Multiple generators reveal sensitivity to generator choice.

The ordered start and goal are sampled uniformly without replacement from the logical cells after generation, independently of topology and without filtering on difficulty or node degree. Both endpoints are on odd raster coordinates, so L is an even integer. For a given size, replicate seed and sample index, the same ordered pair is used for all generators. Separate topology and endpoint seeds are derived using SHA-256. This controls the sampled endpoint coordinates when comparing the generators and avoids implicitly picking endpoints that are distant or dead ends. Random repeated topologies are retained for descriptive estimates of the generator's own distribution and counted in the summaries. Any later learning dataset must split by topology and freeze its manifests.

## Oracle and validation

Breadth-first search (BFS) is the exact shortest-path algorithm for an unweighted graph. It stores each first-visit distance and predecessor. Following the predecessors from the goal back to the start yields the path and its binary supervision mask. The unique path is optimal because every edge has unit cost and the graph is a tree.

We run BFS over the full connected component to retain distance metadata. `W` measures complete layers through distance `L - 1`. Each generated instance is checked for a closed boundary, the expected lattice geometry and number of free cells, connectivity, graph edges equal to graph vertices minus one, a simple contiguous wall-free path from start to goal, ordered BFS distances along the path, and the feasible range of `E`. Unit tests also compare full distance maps against an independent heap-based implementation of Dijkstra, and cover the strict tie convention and the effect of reversing endpoints.

## Experimental design and reproducibility

The default run of `scripts/study_maze_difficulty.py` generates 500 instances per combination of generator, raster size (9, 15, 21, 31) and independent replicate seed (42, 123, 456), for 18,000 total instances. It summarizes medians, 10th and 90th percentiles and within-group Pearson correlations of `L` and `E`. It estimates how frequently a randomly drawn 9 × 9 instance exceeds a randomly drawn 15 × 15 instance in `L` or in both `L` and `E`, within each generator. The comparison uses all pairs to estimate a probability under the empirical marginal distributions, with the constituent maze samples reused. It also compares `E` at fixed raster size 15 and exact `L = 20`, and visualizes two actual Wilson mazes near the conditional 10th and 90th percentiles of `E`.

From the repository root, with Python, NumPy, Matplotlib and pytest installed (see `requirements.txt`):

```bash
python -m pytest -q tests/test_maze_difficulty.py
python -m scripts.study_maze_difficulty
```

Use `--sizes`, `--seeds`, `--samples-per-seed`, `--output` and `--report` to configure another study. Use separate output and report directories when changing the run parameters. The default raw output under `outputs/maze_difficulty/` is Git-ignored. Each `mazes_<size>.npz` contains `x` with shape `(N, 3, size, size)` and `y` with shape `(N, 1, size, size)`. The stored masks are binary `uint8`; when used for training, convert to `float32`. The input channels are wall, start and goal; `y` includes the endpoints. The manifest records per-instance metrics, seeds, hash, coordinates and array index. `reports/maze_difficulty/` holds aggregate summaries, plots, comparisons and run metadata with source and dataset hashes.

See [the executed study results](../reports/maze_difficulty/README.md). The [Wilson v1 dataset protocol](DATASET_PROTOCOL.md) uses these exploratory results to select the reference generator, initial training raster size and absolute difficulty bands.

## References

- [Schwarzschild et al. (2021), Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks](https://arxiv.org/abs/2106.04537). Uses maze dimensions for easy-to-hard extrapolation.
- [Knutson et al. (2024), On Logical Extrapolation for Mazes with Recurrent and Implicit Networks](https://arxiv.org/abs/2410.03020). Studies generalization across size, start degree and cycles.
- [Using Search Algorithm Statistics for Assessing Maze and Puzzle Difficulty (2025)](https://doi.org/10.1016/j.entcom.2025.100925). Investigates algorithm expansion counts as a proxy for human maze difficulty. Our definition of `W` uses strict distance layers for reproducibility.
- [Buck (2011), Maze Generation: Prim's Algorithm](https://weblog.jamisbuck.org/2011/1/10/maze-generation-prim-s-algorithm) and [Maze Generation: Wilson's Algorithm](https://weblog.jamisbuck.org/2011/1/20/maze-generation-wilson-s-algorithm). Practical descriptions of the two standard algorithms.
- [Carnegie Mellon, Breadth-First Search](https://www.cs.cmu.edu/~15210/docs/book.pdf#page=409). Classical BFS distance-layer result.
