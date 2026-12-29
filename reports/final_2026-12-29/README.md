# Final evaluation of M2 with M4 on unseen mazes

One evaluation for issue #20, run on 2026-12-29 on CPU. The system, the mazes, the measures and
the criteria were fixed in [the protocol](../../configs/final_evaluation.yaml) and in the
[decision log](../../docs/DECISIONS.md) before any of these mazes was scored.

## Result

**On long paths (OOD-L), M2 with M4 solves 76.1% of unseen mazes, against 57.3% for M2 at step 8.**
The gain is 18.9 points (95% interval 17.3 to 20.5). The three criteria are met.

Mean over seeds 42, 123 and 456, solved mazes in percent:

| Answer | ID | OOD-L | OOD-E | OOD-LE | 21×21 | 31×31 |
|---|---:|---:|---:|---:|---:|---:|
| M2 at step 8 (training budget) | 98.8 | 57.3 | 98.8 | 43.7 | 48.4 | 20.2 |
| M2 at step 16 | 60.8 | 40.2 | 65.1 | 36.5 | 32.3 | 11.5 |
| Confidence at step 16 | 90.8 | 61.8 | 92.3 | 51.0 | 50.1 | 21.7 |
| **M4 at step 16** | **99.5** | **76.1** | **99.7** | **60.7** | **54.7** | **24.4** |
| Oracle at step 16 (uses labels) | 99.5 | 76.3 | 99.7 | 60.7 | 54.8 | 24.4 |

OOD-L for each seed:

| Seed | Step 8 | M4 at 16 | Gain over step 8 | Gain over confidence |
|---|---:|---:|---:|---:|
| 42 | 61.5 | 79.5 | +18.0 [15.7, 20.4] | +15.1 [12.9, 17.4] |
| 123 | 59.2 | 78.5 | +19.3 [16.9, 21.7] | +17.4 [15.1, 19.8] |
| 456 | 51.1 | 70.4 | +19.3 [16.9, 21.7] | +10.6 [8.7, 12.6] |

M4 loses none of the 1,718 OOD-L answers and none of the 5,930 ID answers that were right at step 8.

![Solve rate by step and by path length](final.png)

Means over the three seeds. The right panel pools the 4,500 mazes of size 15×15.

## What it shows

- **The development scores were not inflated by much.** The same three solvers with the same head
  had 76.6% on the development OOD-L mazes.
- **M4 also beats the best fixed number of steps.** Chosen afterwards on these same mazes, the best
  single step is 10, with 65.9%.
- **The result holds for other trainings of M2.** On four other trainings with seeds 123 and 456,
  M4 gains 17.4 to 20.2 points over step 8. Over the seven trainings, M4 ranges from 63.2% to 79.5%.
- **The longer horizon remains second.** With the same M4 head it solves 70.4% of OOD-L. It keeps
  its answers better without selection: 66.4% at step 16, against 40.2% for the original M2.

## Hand-written path rule (added afterwards)

Without cycles, a mask is the exact path if and only if it avoids walls, contains the start and the goal,
gives each of them one neighbor in the mask and gives every other cell two. This rule has no parameter and
reads no label. It was run after the frozen evaluation and changed no choice. It agrees with the labels on
all 312,000 masks of the three primary solvers, so returning the first valid mask reaches the oracle:
76.3% of OOD-L, against 76.1% for M4. It stops after 10.3 steps on average on OOD-L, while M4 runs all 16.
See [path_rule.csv](path_rule.csv), produced by `python -m report.path_rule`.

## Limits

- M4 recognizes a correct answer, it does not find new ones. It is within 0.2 points of the oracle,
  so the solver sets the limit: 23.7% of OOD-L mazes are never solved between steps 8 and 16.
- Very long paths remain unsolved. From 38 edges, M4 solves 5% of mazes. On 31×31 grids it gains
  4.2 points and reaches 24.4%.
- These mazes have no cycle, so an exact path can be checked locally. The result does not show that
  such a head works on tasks without a local check.
- The intervals resample mazes for fixed solvers. They do not cover the variation between trainings,
  which is larger.
- The mazes come from the same generator and the same difficulty classes as Wilson v2.

## Protocol

- **System.** The original M2 with its own validation threshold, and one M4 head (`mask_max`, 5,825
  parameters) trained on the original seed 42 M2. It keeps the best-scored answer from step 8 to 16.
- **Solvers.** The headline uses run 2, the [released](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/releases/tag/phase2-m4-2026-12-28)
  run with all its files. Runs 1 and 3 and the horizon solvers are secondary.
- **Mazes.** 6,500 fresh draws: 2,000 ID, 1,000 OOD-L, 1,000 OOD-E, 500 OOD-LE, 1,000 of size 21×21
  and 1,000 of size 31×31. None shares its topology with Wilson v1, Wilson v2 or the 30,000 mazes that
  trained or selected the M4 heads, under the eight symmetries of a square.
- **Checks.** A separate script recomputed every label and topology, and recounted all 300 scores
  from the saved outcomes. A rehearsal on the development mazes gave the 82 known scores.
- **Code.** Commit `daa0df1` plus the evaluation code committed with this report, on CPU.

## Files

- [solved.csv](solved.csv): solved mazes per solver, split and answer, and answers lost since step 8.
- [differences.csv](differences.csv): paired differences with 95% bootstrap intervals over mazes.
- [tables.md](tables.md): solve rates of the ten solvers.
- [path_rule.csv](path_rule.csv): score of the hand-written rule, per seed and split.
- [results.json](results.json): criteria, and SHA-256 values of the protocol and outcomes.

The mazes and the outcome of each maze and step are in `checkpoints/final_2026-12-29/`, outside Git.
With the released weights in place, these commands repeat the evaluation from a copy without that
folder:

```bash
python -m scripts.final_evaluation build
python -m scripts.final_evaluation run
python -m scripts.final_evaluation report
```
