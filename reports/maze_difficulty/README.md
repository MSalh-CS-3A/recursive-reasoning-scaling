# Results — maze difficulty study

Run date: 21 December 2026. Scope: descriptive statistics of a synthetic maze distribution, before neural-network training. All results in this report are from the executed study described in [the maze difficulty protocol](../../docs/MAZE_DIFFICULTY.md).

## Dataset and experiment

- 18,000 maze instances: 4 raster sizes × 3 generators × 3 replicate seeds × 500 instances.
- Raster sides 9, 15, 21 and 31 correspond to logical lattice sides 4, 7, 10 and 15, with 31, 97, 199 and 449 traversable raster cells per maze.
- Generators: randomized DFS, randomized frontier-edge Prim and Wilson's uniform spanning tree algorithm. Every generator received the same sampled start and goal coordinates within each size, replicate and sample index.
- BFS supplied the unique optimal path and distances. All instances passed geometry, connectivity, tree, path and difficulty checks.
- The final run completed in 17.78 seconds on CPU. Raw input/target masks and manifest are stored locally under `outputs/maze_difficulty/`. A full rerun reproduced the manifest and all four NPZ files byte for byte, and an archive audit verified every tensor shape, endpoint, path length and topology hash. The fixed study parameters, file checksums, software versions and timings are in [run_metadata.json](run_metadata.json).

## 1. Generator choice substantially affects maze difficulty

The table shows medians calculated from 1,500 samples per group. Values in brackets are the 10th–90th percentile intervals.

| Raster | Generator | L median [p10, p90] | E median [p10, p90] |
|---|---|---:|---:|
| 9 × 9 | DFS | 10 [2, 20] | 5 [1, 12] |
| | Prim | 8 [2, 14] | 8 [1, 16] |
| | Wilson | 8 [2, 16] | 7 [1, 14] |
| 15 × 15 | DFS | 24 [6, 50] | 22 [4, 44] |
| | Prim | 14 [6, 26] | 35.5 [5, 64] |
| | Wilson | 16 [6, 32] | 31 [4, 58] |
| 21 × 21 | DFS | 44 [10, 96] | 50 [9, 95] |
| | Prim | 22 [8, 38] | 79 [13, 144] |
| | Wilson | 26 [8, 52] | 69 [12, 129.1] |
| 31 × 31 | DFS | 88 [20, 196.2] | 128 [22, 229] |
| | Prim | 34 [14, 58] | 184 [33, 346.1] |
| | Wilson | 46 [14, 84.2] | 179.5 [30, 319] |

![Distributions by size and generator](difficulty_quantiles.png)

At raster size 15, DFS yields a median path of 24 steps with 7 dead ends per maze. Prim yields a median path of 14 steps with 17 dead ends. Wilson yields a median path of 16 steps with 14 dead ends. Since the endpoints were paired, the difference is attributable to the generator distribution in this experiment. The median `W` values are respectively 50, 51 and 50 cells, showing how a single exploration-volume measure can conceal a tradeoff between route depth and off-path exploration.

The 15 × 15 per-replicate median `L` ranges were DFS 22–26, Prim 14–16 and Wilson 16–18. The respective `E` ranges were 21–23, 33.5–37 and 30–31. The direction of the generator differences is consistent across these three replicates. See [replicate_summary.csv](replicate_summary.csv) for every group.

## 2. Size is an imperfect difficulty proxy

For each generator, we compare every sampled 9 × 9 instance with every sampled 15 × 15 instance. This estimates the probability that two draws from their empirical distributions are ordered by the proposed metrics in the opposite direction to their sizes.

| Generator | P(L₉ > L₁₅) | P(L₉ > L₁₅ and E₉ > E₁₅) |
|---|---:|---:|
| DFS | 17.85% | 9.06% |
| Prim | 17.71% | 9.37% |
| Wilson | 17.91% | 9.98% |

For all three generators, approximately 18% of 9 × 9 vs 15 × 15 draws have a longer solution in the smaller maze. Around 9–10% have both a longer solution and greater off-path BFS exploration. Each empirical estimate uses 1,500 mazes per size, with their 2.25 million pairwise comparisons sharing observations. These percentages are descriptive and depend on the selected topology and endpoint distributions.

## 3. The pair (L, E) retains distinct information

The scatter plots show each sampled pair. Diamonds mark the marginal medians of each generator. The joint support changes with grid size and includes a structural ceiling `E ≤ N − L − 1`.

![Difficulty pairs by size and generator](difficulty_scatter.png)

At fixed size 15 × 15 and fixed optimal length `L = 20`, the observed exploration cost still varies substantially.

| Generator | Instances | E min | E p10 | E median | E p90 | E max |
|---|---:|---:|---:|---:|---:|---:|
| DFS | 61 | 7 | 11 | 24 | 37 | 44 |
| Prim | 114 | 7 | 25 | 50.5 | 68.7 | 75 |
| Wilson | 99 | 3 | 17.8 | 42 | 64.2 | 76 |

Here are two actual Wilson examples selected near the conditional 10th and 90th percentiles of E. Both have an optimal route of 20 steps, with `E = 18` versus `E = 64` (total layer work `W = 38` versus `W = 84`). In orange, the off-path cells counted by the strict distance definition of E.

![Two Wilson mazes with the same L but different E](matched_mazes.png)

At size 15, the Pearson correlation between L and E is 0.532 for DFS, 0.717 for Prim and 0.664 for Wilson. Positive correlations coexist with a wide conditional spread, which makes both variables relevant and calls for matching or conditioning on the other variable when constructing difficulty groups.

## 4. Duplicate topologies and validation

At size 9, the 1,500 draws per generator contain 1,224 unique DFS topologies, 1,467 Prim topologies and 1,495 Wilson topologies. Taking all three generators together yields 4,151 unique topologies out of 4,500 draws, including some shared topologies across generators. For sizes 15, 21 and 31, all 4,500 topologies at each size are distinct in this run. This demonstrates the importance of explicit topology hashing and group-level splitting across generators, particularly at small sizes. Repeated draws were retained in all descriptive statistics.

The test suite covers 45 combinations of generator, size and seed with independent Dijkstra distance checks, plus tie-order behavior, endpoint direction, invalid generation/endpoints and rejection of malformed paths and mazes. All 49 tests passed.

## 5. Implications for the training protocol

- Choose an initial raster size using measured difficulty coverage and the later neural training budget. The 15 × 15 sample is a useful candidate because it contains overlapping L ranges and substantial conditional E variation across all three generators.
- Consider Wilson as a reference generator for perfect mazes, with DFS and Prim included to probe generator sensitivity. Report per-generator performance, especially if training on a mixture.
- To examine the effect of L, compare instances of increasing route length at comparable E and fixed size. To examine E, compare instances of equal or comparable L at fixed size. Check shared feasible support and report the distributions of other descriptors.
- Build the learning datasets from fresh topology-disjoint manifests after selecting the experimental bands. Keep the locked test dataset independent of this exploratory sample.

These findings describe BFS work and maze structure. Whether either metric predicts the number of neural-network iterations needed for success remains an empirical question for later experiments. The generator comparison applies to connected acyclic mazes with uniformly sampled distinct logical endpoints. Cycles, alternative endpoint policies, other search algorithms and unseen maze families can change the difficulty profile.

Detailed data: [summary.csv](summary.csv), [replicate_summary.csv](replicate_summary.csv), [comparisons.json](comparisons.json), [run_metadata.json](run_metadata.json).
