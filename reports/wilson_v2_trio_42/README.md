# Wilson v2 development · paired T4 comparison, seed 42

On long paths, supervising all eight untied blocks added **17.7 percentage points** over final-only M0. Sharing the block in M2 added a further **16.4 points** at eight steps. Running that same M2 checkpoint to step 16 lost **16.3 points**. This identifies a retention problem on this run. Additional seeds and untouched topologies are needed before drawing a general conclusion.

## Strict solve rate (%)

| Development split | n | M0-Compute | M0-DS | M2 at 8 | M2 at 16 | M2 at 8 minus M0-DS (pp) |
|---|---:|---:|---:|---:|---:|---:|
| ID | 2,000 | 98.2 | 98.7 | 99.15 | 58.55 | +0.45 |
| OOD-L | 1,000 | 28.6 | 46.3 | 62.7 | 46.4 | +16.4 |
| OOD-E | 1,000 | 98.1 | 98.5 | 99.2 | 64.7 | +0.7 |
| OOD-LE | 500 | 16.0 | 21.4 | 47.0 | 42.0 | +25.6 |
| Size 21 | 1,000 | 41.6 | 44.4 | 49.5 | 27.9 | +5.1 |
| Size 31 | 1,000 | 22.1 | 22.1 | 25.5 | 6.7 | +3.4 |

Each model uses its own validation-calibrated threshold, fixed across splits and budgets. At a common 0.5 threshold the OOD-L sequence is 28.6%, 45.4%, 62.7%, 46.7%. Both effects persist. [All scores](scores.csv) include strict solve rate and mean IoU at both thresholds.

## What changes between steps 8 and 16?

| Split | Strict at both | Gained | Lost | Failed at both | Lost / solved at 8 |
|---|---:|---:|---:|---:|---:|
| ID | 1,160 | 11 | 823 | 6 | 41.5% |
| OOD-L | 354 | 110 | 273 | 263 | 43.5% |
| OOD-E | 641 | 6 | 351 | 2 | 35.4% |
| OOD-LE | 150 | 60 | 85 | 205 | 36.2% |
| Size 21 | 229 | 50 | 266 | 455 | 53.7% |
| Size 31 | 64 | 3 | 191 | 742 | 74.9% |

Join M2 rows in `dev/per_example_predictions.csv` by split and maze ID at the calibrated threshold 0.4. Count the four pairs of strict outcomes at steps 8 and 16. A gain means failure at 8 and success at 16, regardless of earlier steps. The two-budget union on OOD-L is 737/1,000, an oracle diagnostic only. No BFS repair or label-based selection enters the primary scores.

Of 273 lost OOD-L solutions, 174 have disconnected masks and 131 include walls at step 16. [Failure flag counts](transitions.csv) overlap. On OOD-LE, mean IoU rises from 0.7744 to 0.8197 while strict solve falls by five points. Small pixel errors can break a path. Evaluate retention and gains separately even when IoU improves.

## Run record and reproduction

27 December 2026 · Colab Tesla T4 · Wilson v2 `bbf2723b4de8cd9579d19b9af9e2520b41b2f42614bb3e8a03071dac2857da8b`. All models saw 10,000 training and 1,000 validation mazes, AdamW, batch 64, 50 epochs and 7,850 updates. Identical epoch order hash prefix `1b86fff9a5d9`. Training times below are rounded run summaries.

| Model | Parameters | Init hash prefix | Best epoch | Threshold | Validation strict | Training time |
|---|---:|---|---:|---:|---:|---:|
| M0-Compute | 606,529 | 294d2501e835 | 10 | 0.5 | 98.6% | 3m05s |
| M0-DS | 606,529 | 294d2501e835 | 36 | 0.3 | 99.4% | 4m13s |
| M2 | 77,441 | b433954b623a | 39 | 0.4 | 99.2% | 4m09s |

All three use 136,224,000 convolution MACs per 15×15 example at depth eight with one final readout. M2 at 16 uses additional compute. The M0 pair shares initialization. M2 has a different parameterization. The displayed 9.3 MB M0 peaks were recorded after resuming completed checkpoints with no further optimizer steps, so exclude them from training memory comparisons. Validation loss averages multiple steps for M2 and uses the final readout for M0-DS. Compare strict solves at the selected checkpoints.

Run [the launcher](../../notebooks/M0_DS_Wilson_v2.ipynb) with `PROFILE="full"`, `GROUP="trio"`, `SEEDS=[42]`, `ATTEMPT=1`. Source artifact `full-trio-42-01.zip`. Run IDs follow `m0-comparison/full/{m0_compute,m0_ds,m2}/42/01`. The training archive recorded local commit `21de3e914c64252f754b6dccc096ca1a941ecb43`. [Published source](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/tree/bfd4ac557470728b4cece27aff8edb62bf82c656) has the identical Git tree `57ea5154138307c5bd0de9bd76ddafb7b72b5804`. Use the original source archive to resume existing runs because the trainer checks the commit ID.

Keep these measurements separate from [the earlier #26 results](../research_b_colab_t4/README.md), which used another batch order. The validation dip at epoch 38 and recovery at 39 concern optimization. The 8→16 comparison freezes epoch 39 and measures inference behavior.

Next, repeat with seeds 123 and 456. Compare candidate updates at the same training horizon, report raw solves at 8, 16, 32 and 64, and count retained and newly solved examples. Watch for a lower step-8 score that could artificially reduce the number of lost solutions. Select on development data and reserve fresh splits for confirmation. Related discussions cover #20, #7, #8 and #28.
