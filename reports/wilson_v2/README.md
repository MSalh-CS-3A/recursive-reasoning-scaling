# Wilson v2 — executed dataset and audit

Generated on 22 December 2026 after review of PR #15. Active dataset for all subsequent model experiments. See [the revised protocol](../../docs/DATASET_PROTOCOL_V2.md).

**Content ID:** `bbf2723b4de8cd9579d19b9af9e2520b41b2f42614bb3e8a03071dac2857da8b`.

## Symmetric recalibration

The v1 review measured 799/1,000 OOD-E samples reverting to ID after swapping endpoints. Wilson v2 instead stratifies on `E_min = min(E_sg, E_gs)`. All 17,500 verified instances preserve E_min, E_max, E_bi, D and half_L under endpoint swap; zero of the 1,000 new OOD-E examples become ID when swapped. The L cutoffs remain 16 and 24; the E_min cutoffs are now 18 and 28. The original Wilson pilot supports all nine cells (minimum 24 instances). The pilot Pearson correlation of L and E_min is 0.755, supporting the need for exact-matched comparisons.

![Symmetric difficulty sampling matrix](difficulty_matrix.png)

## Generated splits and alternative difficulty descriptors

Observed medians and ratios from the frozen dataset:

| Split | Grid | N | L | E_min | E_bi | D | Neg/pos (all pixels) | Neg/pos (free cells) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 15 | 10,000 | 15 | 17.5 | 17 | 26 | 13.96 | 5.45 |
| Validation | 15 | 1,000 | 15 | 17.5 | 18 | 26 | 13.73 | 5.35 |
| Test ID | 15 | 2,000 | 15 | 17.5 | 17 | 26 | 13.99 | 5.46 |
| Test OOD-L | 15 | 1,000 | 26 | 17.5 | 39 | 22 | 6.67 | 2.31 |
| Test OOD-E | 15 | 1,000 | 15 | 33 | 25 | 18 | 12.04 | 4.62 |
| Test OOD-LE | 15 | 500 | 30 | 41 | 41 | 16 | 5.98 | 2.01 |
| Test size 21 | 21 | 1,000 | 26 | 53 | 48 | 36 | 13.84 | 5.70 |
| Test size 31 | 31 | 1,000 | 44 | 131 | 122 | 64 | 18.65 | 8.18 |

At 15 × 15, the lower median D in the OOD cells persists under symmetrical stratification. This confirms that routes classified as harder for BFS may require fewer synchronous dead-end pruning rounds. With 21 × 21 and 31 × 31 grids, median D increases markedly. The two larger tests also have L p90 values of 52 and 88 respectively (compared with 20 in training). These differences enable later tests of alternative solving strategies and longer inference budgets.

Training paths occupy 6.68% of whole-raster pixels and 15.51% of traversable cells. Use the actual training subset to compute loss weights. An OOD threshold remains frozen from validation; strict solve and optimal solve rates are the primary planned performance metrics.

63,136 Wilson candidates generated the 15,500 fixed-size instances. The 2,000 larger-grid instances came from 2,000 further draws. All 13,500 exploratory topologies at the relevant sizes were excluded. Generation and publication took 41.495 seconds on CPU. The dataset contains 17,500 unique topologies up to square symmetry. A separate comparison with the superseded local v1 dataset also found zero shared canonical topologies.

## Matched evaluation contrasts

The counts below are exact match groups, each containing one held-out example from every level. There are three levels in each comparison. The controlled quantity is identical as an integer within each group.

| Comparison | Fixed quantity | Matched triplets | Examples per level |
|---|---|---:|---:|
| Vary E_min, low L | exact L | 124 | 124 |
| Vary E_min, medium L | exact L | 384 | 384 |
| Vary E_min, high L | exact L | 328 | 328 |
| Vary L, low E_min | exact E_min | 209 | 209 |
| Vary L, medium E_min | exact E_min | 367 | 367 |
| Vary L, high E_min | exact E_min | 214 | 214 |
| Vary size 15/21/31 | exact (L, E_min) | 134 | 134 |

The matched-size comparison covers 402 instances in total. These subsets were generated and frozen from held-out geometry before model predictions exist. Report solve and stability curves per contrast, using the group IDs and the same examples at every inference iteration. A sample may be present in different contrasts.

## Audit and reproducibility

The [verification](verification.json) recomputed every archived BFS route and both directional distance maps, validated the symmetric descriptors and matched groups, and checked all topology hashes and content digests. All 65 automated tests passed, including independent leaf-pruning checks, a recompressed NPZ portability test, and the PyTorch loader on larger grids. A second full generation in another directory reproduced the content ID and all canonical and physical checksums. The recompression test separately demonstrated that differing physical bytes preserve the canonical ID for identical arrays and manifests.

See [dataset summary and raw content digests](dataset_summary.json) and [per-cell distributions](cell_summary.csv). Raw data and the full matched manifest are in `data/wilson_v2/` outside Git. The v1 report remains historical review evidence.
