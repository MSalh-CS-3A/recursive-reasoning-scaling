# Wilson v1 — learning dataset protocol

**Historical protocol.** Superseded by [Wilson v2](DATASET_PROTOCOL_V2.md) following review of PR #15. Use v2 for neural experiments.

This is the first fixed-size dataset for issue [#2](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues/2). It follows the [exploratory difficulty study](MAZE_DIFFICULTY.md) and the decision to use Wilson as the reference generator of perfect mazes. The dataset is intended for the initial CNN and recurrent-model comparisons.

## 1. Sampling distribution and labels

Use Wilson's uniform spanning-tree algorithm on a 7 × 7 logical lattice, represented by a closed-border 15 × 15 binary raster. Each candidate consists of a fresh topology and two distinct uniformly sampled logical endpoints, with independent deterministic seeds. The raster graph has 97 traversable cells. Acyclicity ensures uniqueness of the simple route between endpoints. Unit-cost BFS returns the optimal route and complete start-distance map. The output label is the binary mask of the route, including start and goal.

For each candidate, calculate `L = d(s,g)` (shortest-path length in raster edges), `W = |{v: d(s,v) < L}|` and `E = W - L`. A candidate is characterized by the pair `(L,E)`. The graph structure, shortest-path target and metrics are validated for every accepted sample. See [MAZE_DIFFICULTY.md](MAZE_DIFFICULTY.md) for definitions and rationale.

## 2. Choose difficulty bands using the exploratory dataset

The study provided 1,500 Wilson samples at raster size 15. Using these only for calibration, we set absolute cutoffs near the central part of the distribution and verify that all nine joint cells have observed support. The chosen cutoffs are frozen in [configs/wilson_v1.yaml](../configs/wilson_v1.yaml).

| Band | L (edges) | E (off-path cells) |
|---|---:|---:|
| Low | 2–14 | 0–24 |
| Medium | 16–22 | 25–39 |
| High | ≥ 24 | ≥ 40 |

L is even because the endpoints are logical cells. These cutoffs are design choices based on the exploratory sample and available compute. The categories describe each axis separately. Low-low corresponds to short routes and limited exploration, high-high to long routes and greater exploration. Mixed cases are scientifically informative, so keep the full two-dimensional category.

The natural pilot distribution across the nine cells is:

| L ↓ / E → | Low | Medium | High |
|---|---:|---:|---:|
| Low | 492 | 103 | 52 |
| Medium | 82 | 127 | 196 |
| High | 37 | 93 | 318 |

A dataset sampled directly from Wilson would inherit these unequal proportions. The observed counts support a quota design over all nine cells, including the less frequent high-L/low-E and low-L/high-E cases. We use rejection sampling to balance the requested cells. Consequently the experimental distribution is a reweighted Wilson distribution, conditional on the selected difficulty cell.

## 3. Freeze split roles and quotas before generating

Training and validation sample from the four cells with `L < 24` and `E < 40`. Test ID uses the same cells. The remaining cells comprise three fixed-size extrapolation tests.

| Split | Cells | Samples per cell | Total |
|---|---|---:|---:|
| train | low/medium L × low/medium E | 2,500 | 10,000 |
| validation | same four cells | 250 | 1,000 |
| test_id | same four cells | 500 | 2,000 |
| test_ood_l | high L × low/medium E | 500 | 1,000 |
| test_ood_e | low/medium L × high E | 500 | 1,000 |
| test_ood_le | high L × high E | 500 | 500 |
| **Total** | | | **15,500** |

The training count follows the proposed main target. Equal test quotas across all nine cells make the evaluation matrix interpretable. Report results separately for each cell, each OOD split and ID. Use validation for checkpoint selection, hyperparameters and thresholds. Reserve all test splits until the experimental settings are frozen. Any later comparisons that condition on exact L/E or additional descriptors must use the saved metadata and describe the matched sample sizes. Holding one difficulty **band** fixed provides approximate control; the other features and within-band distributions can still vary.

## 4. Generate, classify, accept and allocate

1. Freeze a distinct deterministic seed stream for the new dataset and independent endpoint/topology seeds for every proposed candidate. Do this after fixing thresholds and quotas.
2. Generate the Wilson topology and endpoints. Solve BFS and compute `(L,E)` to identify the joint cell.
3. If the cell is full, skip it. If the topology has already been accepted or was used in the size-15 exploratory dataset (any of the three generators), skip it. Topology identity is checked under all eight square rotations/reflections, excluding augmented variants across splits as well as exact duplicates.
4. For each cell, a separately seeded random permutation of the split quotas is fixed before sampling. Assign each accepted instance to the next slot of its cell. A topology appears at most once in the entire dataset. Splits use the same sampler conditional on their designated cells; the shuffled allocations prevent assignment in blocks of generation time.
5. Save the input, label, metadata and hashes. Continue until every quota is reached. If the candidate budget is exhausted, the builder raises an error without publishing an incomplete dataset. A frozen output directory cannot be overwritten; reproduce in a separate directory.

All proposed samples count toward the recorded acceptance diagnostics, including discarded full-cell proposals. Topology deduplication and exclusion of exploration samples are enforced before publishing.

## 5. Data format and downstream API

The local output is `data/wilson_v1/` (Git-ignored). Each split has a compressed NPZ archive and a CSV manifest. `x` is binary `uint8` with shape `(N,3,15,15)` and channels **walls, start, goal**. `y` is binary `uint8` with shape `(N,1,15,15)`. The PyTorch loader converts both to `float32`. Each manifest includes split, array index, exact and canonical topology hashes, generation/endpoint seeds, `(L,W,E)`, axis bands, endpoint coordinates, Manhattan distance, detour ratio, turns, junctions, dead ends and endpoint degrees. `dataset.json` records the configuration, per-split summaries, file checksums, source hashes, calibration provenance, dataset ID and measured generation cost.

```python
from torch.utils.data import DataLoader
from src.data.dataset import MazeDataset

train = MazeDataset("data/wilson_v1", "train", per_cell_limit=250)  # balanced 1,000-example pilot
val = MazeDataset("data/wilson_v1", "validation", per_cell_limit=50)  # balanced 200-example pilot

x, y, metadata = next(iter(DataLoader(train, batch_size=16, shuffle=True)))
# x [16, 3, 15, 15], y [16, 1, 15, 15], metadata["L"] and metadata["E"] [16]
```

Use `per_cell_limit=8` on the training set to obtain a deterministic 32-example smoke subset. Omit it for main experiments. The selected subset is a balanced prefix in each training or validation cell. Train-only positive/negative pixel counts are saved for the loss-design step; class imbalance changes with L, and weights must be computed from the actual training subset when applicable.

## 6. Reproduce and audit

From the repository root, with the environment described in the README:

```bash
python -m scripts.study_maze_difficulty
python -m scripts.build_wilson_dataset
python -m scripts.verify_wilson_dataset
python -m pytest -q
```

The builder requires the previous study's manifest and matching raster archive. If they already exist, use them directly. To reproduce an existing frozen dataset, use a separate path for `--output` and `--report`. The verification script checks dataset and calibration hashes, canonical uniqueness across splits, input masks, quotas and every stored shortest-path target and its metadata against a new BFS run. Unit tests also compare the BFS oracle with independent Dijkstra distances.

See the [executed dataset report](../reports/wilson_v1/README.md) for measured acceptance, split counts, class balance and verification status.
