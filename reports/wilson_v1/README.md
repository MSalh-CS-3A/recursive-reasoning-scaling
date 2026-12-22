# Frozen learning dataset — Wilson v1

**Historical dataset.** Superseded by [Wilson v2](../wilson_v2/README.md) after the directional-difficulty review.

Generated on 21 December 2026. See the [dataset protocol](../../docs/DATASET_PROTOCOL.md) for how the thresholds, quota allocation, BFS labels and split isolation were defined. Full run metadata are in [dataset_summary.json](dataset_summary.json), with ID `73b940b37b453a7ae7fafd532c17e8ad8e05ef6f8773b04bf98a4e8c2504fb35`.

## Difficulty matrix

![Calibration sample and frozen joint difficulty grid](difficulty_matrix.png)

The blue area in the right panel contains training, validation and ID test samples. Every blue cell also includes 250 independent validation samples. The five orange cells contain OOD test samples (high L, high E, or both). The nine cells contain equal numbers of test samples, which supports per-cell comparisons.

## Actual generation results

| Split | Samples | Positive target pixels, whole raster |
|---|---:|---:|
| Train | 10,000 | 6.72% |
| Validation | 1,000 | 6.71% |
| Test ID | 2,000 | 6.71% |
| Test OOD L | 1,000 | 13.69% |
| Test OOD E | 1,000 | 7.62% |
| Test OOD L and E | 500 | 14.41% |
| **Total** | **15,500** | |

58,499 Wilson proposals were generated, classified and solved using BFS. 15,500 (26.50%) filled the planned quotas; 42,999 proposals fell in cells whose quota was already filled. Each accepted proposal received its split assignment from the pre-shuffled slots. Generation and publication took 24.024 seconds on CPU. There were zero accepted duplicate topologies and zero overlaps with the exploratory dataset, including rotations and reflections. The least common cell in the natural calibration data, high L/low E, still yielded 500 test instances.

Training paths occupy 151,096 of 2,250,000 target pixels. If a whole-raster weighted BCE is later selected using the full training split, its negative-to-positive ratio is approximately 13.89. Compute the ratio separately for any smaller training subset. Pixel accuracy can be dominated by background; strict path validity and optimal solve rate will be important model metrics.

## Within-cell characteristics

The test-set medians illustrate the coverage of each cell. Each entry is `(median L, median E)` computed marginally from 500 instances.

| L ↓ / E → | Low | Medium | High |
|---|---:|---:|---:|
| Low | (8, 9) | (12, 30) | (14, 45) |
| Medium | (18, 18) | (18, 32) | (20, 50.5) |
| High | (26, 20) | (30, 34) | (30, 53) |

The absolute bands are held fixed when comparing rows or columns, but the within-band medians still shift in some cases. Future iteration-scaling analyses should use [cell_summary.csv](cell_summary.csv) and the underlying per-example metadata when matching or conditioning on L and E. The dataset is balanced by its designed difficulty cells, so aggregate performance describes this prescribed evaluation distribution.

## Verification

The [verification manifest](verification.json) records the full audit of archived inputs, exact BFS labels, metadata, checksums, cell quotas and split isolation. All 59 automated tests passed. A complete rerun in a separate directory produced the same dataset ID and identical SHA-256 hashes for all 12 split files. The full dataset's PyTorch loader was exercised on the balanced smoke and pilot subsets (32 training, 1,000 training and 200 validation); batches had the expected float32 input/target shapes and collated L/E metadata. The data are stored in the Git-ignored `data/wilson_v1/` directory. Use the [PyTorch dataset API](../../src/data/dataset.py) to access them in the training harness. The test sets are held for the final model evaluations.
