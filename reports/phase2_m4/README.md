# Longer training horizon and learned answer selection

Two exploratory experiments for issue #20, run on 2026-12-28 with M2 and seeds 42, 123 and
456. Experiment A asks whether training from later states preserves solutions. Experiment B
(M4) asks whether a small network can recognize a correct answer among the ones a frozen
solver produces. The experiments ran three times on Kaggle. The first run is analyzed in detail,
then compared with the two others in [repeated runs](#repeated-runs). Setup, criteria and alternatives are in the [decision log](../../docs/DECISIONS.md).

**All scores below are development results.** Wilson v2 guided these choices. The chosen system
was then scored once on unseen mazes: see the [final evaluation](../final_2026-12-29/README.md).

## Findings

1. **The longer horizon preserves solutions, up to a point.** At 32 steps M2 still solves
   62.6% of OOD-L on average, against 0.1% before and 0.4% for the control. At 64 steps it
   falls to 46.1%, and seed 456 drops to 29.1%.
2. **It does not reliably solve more mazes.** Its best single step on OOD-L is higher than the
   original M2 on two seeds (+2.7 and +3.8 points) and lower on the third (-9.8). The number of
   mazes solved at any step from 8 to 32 falls on all three seeds.
3. **M4 on the original M2 gives the best result.** At 16 steps it solves 77.5% of OOD-L,
   against 59.5% at step 8 and a ceiling of 77.6% for any selection rule.
4. **M4 heads trained on a horizon solver fail, but a transferred head does not.** The
   head trained on the original seed 42 M2 reaches the ceiling within two mazes on all 16
   solver and split pairs tested, without retraining. On ten new solvers from the repeated
   runs, it stays within four mazes of it.
5. **A seed does not fix a GPU run.** With seed 123, the original M2 solves 55.2%, 60.9% and
   45.2% of OOD-L at step 8 in the three runs. On the mean over seeds, the original M2 with M4
   ranks first in each run.

## Solved mazes on OOD-L (%)

Run 1.

| Solver | Answer | Seed 42 | Seed 123 | Seed 456 | Mean |
|---|---|---:|---:|---:|---:|
| Original M2 | Step 8 | 62.7 | 55.2 | 60.7 | 59.5 |
| Original M2 | Last answer at 16 | 46.4 | 29.6 | 39.7 | 38.6 |
| Original M2 | Confidence at 16 | 65.2 | 54.7 | 61.7 | 60.5 |
| **Original M2** | **M4 at 16** | **80.4** | **72.9** | **79.1** | **77.5** |
| Original M2 | Oracle at 16 (uses labels) | 80.5 | 73.3 | 79.1 | 77.6 |
| Control, 50 more epochs | Step 8 | 44.1 | 36.5 | 53.2 | 44.6 |
| Horizon 24 | Last answer at 16 | 71.6 | 66.1 | 57.2 | 65.0 |
| Horizon 24 | Last answer at 32 | 69.1 | 64.3 | 54.3 | 62.6 |
| Horizon 24 | Confidence at 16 | 72.2 | 66.9 | 59.0 | 66.0 |
| Horizon 24 | Its own M4 head at 16 | 69.8 | 66.0 | 56.5 | 64.1 |
| Horizon 24 | Transferred M4 head at 16 | 74.1 | 70.4 | 61.0 | 68.5 |
| Horizon 24 | Oracle at 16 (uses labels) | 74.3 | 70.5 | 61.1 | 68.6 |

M4 on the original M2 also leads on the other splits at 16 steps. Means over seeds, M4 then
step 8: ID 99.6 and 99.0, OOD-LE 62.0 and 43.7, 21×21 58.1 and 48.7, 31×31 29.2 and 24.9.
On these three solvers M4 loses 3 of the 1,786 OOD-L mazes solved at step 8, and none on ID.

![Solve rate by number of steps, seed 42](horizon_curves.png)

The figure shows seed 42 and raw answers in run 1.

## Experiment A: longer horizon

Both arms continue the original M2 for 50 epochs. The horizon arm starts half of its batches
after 1 to 24 steps without gradient. The control always starts from the initial state.

- The control loses OOD-L accuracy at step 8 on every seed (59.5% to 44.6%). Fifty more
  epochs at eight steps hurt long paths, so comparing the horizon arm only with the control
  overstates its value. The original M2 is the relevant reference.
- Among mazes solved at step 8, the horizon arm keeps 1,512 of 1,648 OOD-L solutions at every
  step from 8 to 32. The control keeps 1 of 1,338 and the original M2 none.
- In run 1, no seed meets the stability criterion (at most 1 point lost on validation from 8 to 64
  steps): the losses are 8.8, 1.8 and 17.0 points. Training covers at most 32 steps.
- The planned criterion against the control (OOD-L at 32 above it, ID at 8 at most 1 point
  below) is met on all three seeds.

## Experiment B: M4

M4 reads the maze and the mask probabilities at each step, scores the whole answer, and keeps
the best one since step 8. It has 5,825 parameters and never sees the labels at inference.

- On the original M2 and on the control, M4 meets its three criteria for all seeds. On the
  original M2, OOD-L gains over confidence are 15.2, 18.2 and 17.4 points. Every 95%
  interval starts at 13.0 points or more.
- Among the four heads, max pooling over the maze and the mask ranks first on OOD-L for these
  six solvers. The head with the solver state and mean pooling reaches 69.4% on the original M2.
- On the horizon solvers, the M4 head trained for each one falls below confidence on OOD-L by
  2.4, 0.9 and 2.5 points (the interval includes 0 for seed 123).

**Why it fails there.** The horizon solver rarely changes a right answer into a wrong one on
training-like mazes. Only 17 to 24 of 2,000 ID mazes have both right and wrong answers between
steps 8 and 16, against 747 to 996 for the original M2. Its head sees few errors to learn from.
To test this, the head trained locally on the original seed 42 M2 was applied unchanged to other
solvers. It beats confidence on OOD-L for all three horizon solvers (+1.9, +3.5 and +2.0
points, intervals above 1). This supports the explanation. It does not prove it, and the test
was chosen after seeing the failure. The repeated runs then gave ten solvers that played no part
in this choice. The same head beats confidence on all ten, on OOD-L and OOD-LE, with every
interval above 0. The state-reading head does not transfer: on OOD-L it falls below confidence
on all 15 solvers tested.

## Repeated runs

The notebook ran three times with the same code, data and seeds. Seed 42 of the original M2 is
the same checkpoint each time. All other solvers were trained again, and their weights differ
because GPU training is not bitwise deterministic here. Means over the three seeds on OOD-L (%):

| Solver | Answer | Run 1 | Run 2 | Run 3 |
|---|---|---:|---:|---:|
| Original M2 | Step 8 | 59.5 | 58.8 | 55.5 |
| Original M2 | Its own M4 head at 16 | 77.5 | 76.6 | not stored |
| Original M2 | Seed 42 M4 head at 16 | 77.5 | 76.6 | 73.8 |
| Original M2 | Oracle at 16 (uses labels) | 77.6 | 76.7 | 74.0 |
| Horizon 24 | Last answer at 16 | 65.0 | 67.5 | 65.3 |
| Horizon 24 | Last answer at 32 | 62.6 | 65.4 | 62.0 |
| Horizon 24 | Its own M4 head at 16 | 64.1 | 63.8 | not stored |
| Horizon 24 | Seed 42 M4 head at 16 | 68.5 | 71.1 | 67.7 |
| Horizon 24 | Oracle at 16 (uses labels) | 68.6 | 71.3 | 67.8 |

- On the mean, the original M2 with M4 is the best system in every run. With the seed 42 head it
  also leads in eight of nine pairs. In run 3 with seed 123, the horizon solver leads (65.4%
  against 64.0%).
- The horizon solver keeps 90 to 93% of the OOD-L solutions of step 8 at every step up to 32.
- Its best single step on OOD-L beats the original M2 in six of nine pairs, by 1.7 to 9.1
  points, and loses 3.2 to 9.8 points in the three others. It solves fewer mazes at any step
  from 8 to 32 in eight of nine pairs.
- One of the nine horizon solvers meets the stability criterion (run 2, seed 123).
- M4 heads trained on a horizon solver fall below confidence again in run 2, by 7.6, 1.8 and
  6.9 points.

## What this does and does not show

- M4 is learned verification. In a maze without cycles, exactness can be checked in 3×3
  windows, and a hand-written path check would reach the same ceiling. The result does not
  show that the solver reasons better, nor that such a head works on tasks without a local check.
- After M4, the limit is the solver: 22.4% of OOD-L mazes are never solved between steps 8
  and 16.
- Each mean covers three training seeds. The bootstrap intervals resample mazes for one trained
  solver and do not measure variation between seeds.

## Files and provenance

Tracked here, with a `run` column:

- [horizon.csv](horizon.csv): solved counts per seed, arm, split and step for the three runs,
  recomputed from the per-maze outcomes.
- [selection.csv](selection.csv): solve rates of every readout in experiment B, in percent, for
  runs 1 and 2.
- [transfer.csv](transfer.csv): the seed 42 head applied to other solvers, at 16 steps.
- [weights.csv](weights.csv): path, size and SHA-256 of every stored weight file.

The weights and per-maze outcomes are attached to the
[phase2-m4-2026-12-28 release](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/releases/tag/phase2-m4-2026-12-28),
since Git does not track them ([rule](../../CONTRIBUTING.md#architecture-source-and-saved-weights)).
From the repository root, this restores them in `checkpoints/phase2_m4/`:

```bash
gh release download phase2-m4-2026-12-28 --pattern 'phase2-m4-*.zip' --dir checkpoints
unzip -n 'checkpoints/phase2-m4-*.zip' -d checkpoints
```

`phase2-m4-weights.zip` holds the weights, histories, metadata, tables and the outcomes of
experiment A. `phase2-m4-scores.zip` adds the score of every answer in experiment B and is only
needed to study the heads in detail.

| Folder | Content |
|---|---|
| `run1/` | Nine solvers and the report of A. The heads of B were lost with the session. |
| `run2/` | Nine solvers, their nine head files and both reports. **Use this run to reproduce A and B.** |
| `run3/` | Nine solvers and the report of A. |
| `local_seed42/` | The original seed 42 M2 with the head used for the transfer test, trained on CPU. |

Each run follows the layout that `find_solvers` reads: `phase1/m2/<seed>/`,
`phase2/m2/h00/<seed>/` (control) and `phase2/m2/h24/<seed>/` hold `best.pt`, and
`m4/m2/<training>/<seed>/` holds `heads.pt`. To list the solvers of run 2:

```python
from pathlib import Path
from src.training.quality import find_solvers

run = Path("checkpoints/phase2_m4/run2")
solvers = find_solvers(["m2"], [42, 123, 456], run / "phase1", run)
```

All 27 solver files were loaded with this code on CPU. They give the same OOD-LE outcomes as
Kaggle for every maze and step up to 16. The nine head files of run 2 also give the same number
of solved mazes for each of the four heads.

Code `3bd083f` plus the M4 changes committed with this report (package stamp `m4-9abe513f6aa9`), Wilson v2
`bbf2723b4de8`, Tesla T4 on Kaggle, PyTorch 2.11.0+cu130. Runs 1 and 3 were interactive
sessions, run 2 a saved version. Each 50-epoch arm took under 5 minutes and 262 MB of GPU
memory in run 1. The run 1 numbers of experiment B come from the notebook output, copied before
the session ended. Its last answer, confidence and oracle rates were recomputed from the archive
of A: all 378 values match.
