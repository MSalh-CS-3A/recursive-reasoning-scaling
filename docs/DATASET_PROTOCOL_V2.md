# Wilson v2 — symmetric difficulty and fixed evaluation sets

Wilson v2 supersedes the directional [Wilson v1 protocol](DATASET_PROTOCOL.md) after review of PR #15. Use v2 for all neural training and evaluation. The original exploratory study remains the calibration source. No neural training has used v1.

## 1. Symmetric task definition

A Wilson maze is a uniform spanning tree of a logical square lattice, rasterized with walls and orthogonal unit-cost edges. Start and goal are distinct, uniformly sampled logical cells. BFS gives the unique optimal route P and the complete distance maps from each endpoint. The target mask includes both endpoints. Swapping the endpoints preserves P and its length L.

Let `W_sg = |{v : d(s,v) < L}|` and `E_sg = W_sg − L`. Define `E_gs` analogously for BFS from the goal. The strict distance convention excludes the target layer and is independent of tie order. The review established that 799 of 1,000 v1 OOD-E samples returned to an ID category after swapping endpoints. The new primary difficulty is:

`(L, E_min)`, with `E_min = min(E_sg, E_gs)`.

A high `E_min` requires high extra work for BFS from either endpoint. This condition and the resulting difficulty cell are invariant under endpoint exchange. The metric describes the best of the two single-ended BFS exploration counts; neural difficulty will be measured experimentally.

The following descriptors are stored to investigate different solving strategies:

| Descriptor | Definition and interpretation |
|---|---|
| L | Optimal path length in raster edges. Nominal depth of one-sided unit-step propagation. |
| E_sg, E_gs | Extra BFS cells in the two directions. `E` and `W` remain legacy aliases for the start-oriented values. |
| E_min, E_max | Minimum and maximum of E_sg and E_gs. Use E_min for all v2 bands. |
| half_L | Ceiling of L/2; nominal depth of balanced bidirectional propagation. |
| E_bi | Number of off-path vertices with `min(d(s,v), d(g,v)) < ceil(L/2)`. For these even-length routes, it counts off-path exploration in strict layers before balanced BFS fronts meet. |
| D | Maximum distance of a traversable cell to P, computed as `max_v (d(s,v) + d(g,v) − L)/2` in a tree. Equals the synchronous leaf-removal depth when endpoints are protected. |

All symmetric descriptors are checked after endpoint exchange. Tests independently simulate synchronous dead-end pruning and verify D. In E4, record first correct iteration per example and relate it to L, E_min, both directional E values, E_bi and D. These relationships are algorithmic hypotheses. A network can process spatial information in parallel, and correlations alone cannot identify its internal algorithm.

## 2. Recalibration and quotas

The original 1,500 Wilson 15 × 15 samples were solved in both directions. E_min has observed 10th/50th/90th percentiles of 3, 23, 43. We retained the L cutoffs 16 and 24, and selected E_min cutoffs 18 and 28 after checking joint support and the common exact-value support of the planned contrasts. The nine cells have at least 24 observations each in this calibration. The complete design is frozen in [configs/wilson_v2.yaml](../configs/wilson_v2.yaml).

| Band | L (edges) | E_min (cells) |
|---|---:|---:|
| Low | 2–14 | 0–17 |
| Medium | 16–22 | 18–27 |
| High | ≥ 24 | ≥ 28 |

L is even on this raster because both endpoints are logical cells. The natural Wilson frequencies are:

| L ↓ / E_min → | Low | Medium | High |
|---|---:|---:|---:|
| Low | 494 | 118 | 35 |
| Medium | 65 | 139 | 201 |
| High | 24 | 73 | 351 |

The fixed-size study uses rejection sampling with equal quotas per cell to inspect the full joint grid. This reweights the natural Wilson distribution. Train, validation and ID test contain the four cells with L < 24 and E_min < 28. The remaining five cells are held out to test extrapolation in L, E_min, or both. Equal test counts per cell support descriptive cell-wise comparisons; exact matching below provides improved control.

| Split | Raster | Count | Distribution |
|---|---:|---:|---|
| train | 15 | 10,000 | 2,500 per ID cell |
| validation | 15 | 1,000 | 250 per ID cell |
| test_id | 15 | 2,000 | 500 per ID cell |
| test_ood_l | 15 | 1,000 | 500 per high-L/low or medium-E_min cell |
| test_ood_e | 15 | 1,000 | 500 per high-E_min/low or medium-L cell |
| test_ood_le | 15 | 500 | high-high cell |
| test_size_21 | 21 | 1,000 | Fresh natural Wilson draws |
| test_size_31 | 31 | 1,000 | Fresh natural Wilson draws |
| **Total** | | **17,500** | |

The larger tests use the unchanged endpoint policy and 15 × 15 difficulty cutoffs for descriptive labels, without imposing quotas on the larger-grid difficulty cells. They jointly change size and the natural difficulty distribution. They provide a broader extrapolation benchmark for fully convolutional models. The matched-size contrast controls L and E_min on the overlapping support. Evaluate each test split independently and reserve all test predictions until configurations and thresholds have been selected on validation.

## 3. Exact-matched comparisons

The previous band-only design left differences in the within-band distributions of L and E. Wilson v2 also freezes `matched_comparisons.csv`. It uses only the input difficulty descriptors of held-out samples, before neural training. No samples are added to or removed from the main test splits.

- **Vary E_min at fixed L:** within each L band, group the three E_min levels by exact integer L. For every shared value, take the minimum available count from each of the three levels, in deterministic manifest order.
- **Vary L at fixed E_min:** within each E_min band, match the three L levels on exact integer E_min by the same rule.
- **Vary size:** match the 15, 21 and 31 held-out samples on the exact pair (L, E_min).

Each match ID identifies a triplet of distinct test instances with the same controlled quantity. Report per-comparison solve curves and counts alongside the unfiltered per-cell and per-split results. A sample can appear in multiple distinct contrasts; each comparison contains unique sample IDs. The matched contrasts estimate differences on shared support. Other structural properties such as D, endpoint distance and branching can still differ.

Join `matched_comparisons.csv` with per-example prediction records using `id` (and `split`). The dataset loader exposes these identifiers, difficulty metrics and grid side. The contrast manifest contains `comparison`, `match_id`, `level`, `split`, `id`, `size`, `L` and `E_min`.

## 4. Generation and isolation

Freeze seed 20261221 and a distinct v2 namespace for topology/endpoint seed derivation. Generate and solve candidates, calculate E_min, then allocate a randomly shuffled pre-reserved split slot within each eligible fixed-size cell. Draw the larger-size test streams separately and retain each unique candidate irrespective of its difficulty. Exclude all exploratory topologies at sizes 15, 21 and 31 (all three exploratory generators) and exclude repeated topologies under all eight square symmetries across the dataset. A topology appears once only. Publish the directory only after all quotas are filled. A frozen destination cannot be overwritten.

The raw files reside in Git-ignored `data/wilson_v2/`. Each split has CSV metadata and an NPZ archive with binary `uint8` tensors `(N,3,H,W)` and `(N,1,H,W)`, with wall/start/goal channels and optimal-path mask. `MazeDataset` converts to float32 and supports the different raster sizes without padding. Batch each split separately.

```python
from torch.utils.data import DataLoader
from src.data.dataset import MazeDataset

train = MazeDataset("data/wilson_v2", "train", per_cell_limit=250)
val = MazeDataset("data/wilson_v2", "validation", per_cell_limit=50)
x, y, metadata = next(iter(DataLoader(train, batch_size=16, shuffle=True)))
# x [16,3,15,15], y [16,1,15,15], metadata["E_min"] [16]
```

Use 8 training instances per cell for the 32-example smoke subset. The smoke and pilot configs reference v2.

## 5. Portable identity and training seeds

The dataset ID hashes the canonical configuration, ordered manifest values, matched-comparison manifest and raw arrays (dtype, shape, C-order bytes). NPZ ZIP compression and CSV physical formatting are excluded from content identity. Physical archive checksums remain transport diagnostics; verification accepts a repacked archive if every canonical content hash and semantic check agrees. Calibration identity also hashes its raw tensors and ordered manifest values. Different underlying arrays or manifest values produce a different content ID. Python/NumPy version and code hashes are recorded alongside the ID. Share the same frozen dataset or reproduce and compare this ID before running comparisons.

Use the same dataset, split and deterministic balanced subsets for both teammates. Agree on paired training seeds 42, 123, 456 as the compute budget allows. Seed the model initialization and minibatch-order RNGs separately and log the seed, dataset ID, selected subset, config, commit, PyTorch version and device. Different architectures consume random numbers differently, so common seeds alone cannot guarantee identical initial weights. Use repeated runs to describe variability.

## 6. Class balance and predictive evaluation

For every split report both whole-raster and traversable-only negative/positive pixel ratios. Walls are known easy negatives. A whole-raster weighted BCE would count them in the imbalance estimate; a free-cell-weighted objective should calculate weights from the training subset's free cells and retain a wall-violation penalty or a predeclared deterministic wall mask. Discuss weighted BCE and alternative objectives (e.g. BCE + Dice) in issue #4 before training. Compute any weights from the actual training subset only and select thresholds on validation. The foreground fraction varies substantially with route length and grid size.

Primary results should emphasize strict path validity and optimal solve rate, including rejection of walls, missing endpoints, extra components and branches. Also report exact match and IoU. Keep the threshold fixed for ID/OOD evaluation and prohibit BFS repair of predictions. No training loss or neural performance is claimed in this dataset PR.

## 7. Reproduce and verify

From the repository root, after installing the dependencies in `requirements.txt`:

```bash
python -m scripts.study_maze_difficulty  # if the original exploratory archive is absent
python -m scripts.build_wilson_v2
python -m scripts.verify_wilson_v2
python -m pytest -q
```

Use `--output` and `--report` for a separate reproduction. The audit checks every shortest path and both distance maps, all symmetric descriptors, topology isolation, quotas, content hashes and matching constraints. See [the executed v2 report](../reports/wilson_v2/README.md) for sample counts, measured ratios and verification evidence.
