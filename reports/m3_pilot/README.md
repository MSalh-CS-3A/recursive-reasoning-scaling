# Can a learned write gate preserve correct predictions?

This is a single-seed development pilot. The [full M2 run](../wilson_v2_trio_42/README.md)
lost 273 of 627 long-path solutions from step 8 to 16. The pilot asks two questions.
Does the model solve more unfamiliar examples at its training budget? Does it keep
those solutions while finding new ones beyond that budget?

## What the predictor learns

[MemoryCNN](../../src/models/memory.py) has a spatial workspace and one answer logit
per pixel. A shared two-convolution residual block processes the workspace, the
original input and bounded feedback from the previous answer. RMS normalization
across channels controls the scale at each location. A shared head proposes a new
answer and a write probability. The initial answer is zero.

$$
h_t = \mathrm{RMSNorm}\big(B_\theta(h_{t-1},x,\tanh(a_{t-1}/2))\big),\qquad
(p_t,w_t) = H_\theta(h_t),\qquad
a_t = a_{t-1}+\sigma(w_t)(p_t-a_{t-1}).
$$

For the control, set the write probability to one and use the proposal directly.
The second head channel is computed but unused in this control. The model has no
branch on channel semantics, connectivity test, search procedure or termination
rule. It uses the same training targets and weighted loss as M2. Transfer beyond
dense binary prediction on Wilson mazes remains untested.

## Pilot setup

Wilson v2 `bbf2723b4de8`, seed 42, CPU, PyTorch 2.15.0+cpu, code `55d236759459`.
The matched M2 YAML and secondary analysis were added in the follow-up commit.
Each model uses 32 channels, 1,000 training examples, 200 validation examples,
25 epochs, 400 AdamW updates, batch size 64, learning rate 0.003 and mean
supervision over eight iterations. The M3 models each allocate 20,642 parameters
and use 35,560,800 convolution MACs at eight steps on a 15×15 raster.
The two M3 initial states share hash prefix `0fb6db209499`. Training IDs,
validation IDs and epoch orders have prefixes `581608057896`, `4b8bf4226590` and
`462035f99baf`. The checkpoint criterion is validation strict solve at 0.5,
then IoU. Each validation-calibrated threshold stays fixed across budgets and splits.

The primary prediction is the raw mask. A secondary rule, introduced **after**
seeing pilot instability, retains the entire prediction with highest mean
log confidence since step eight. For each logit z, confidence contributes
`log sigmoid(abs(z - logit(tau)))`. Earlier answers win ties. Selection uses no
labels, future steps, domain checks or feedback into the network. A confident
error can win. We report exact target masks, equivalent to valid solutions on
these unique-path trees. This equivalence need not hold on other tasks.

## Development results

The gated checkpoint peaked at epoch 25 (53.0% validation at 0.5, 54.5% at
0.7). Direct replacement peaked at epoch 23 (49.5% at 0.5). The first
model was still improving at the pilot budget boundary.

| Model on OOD-L | Threshold | Solved at 8 | Last at 16 | Confidence at 16 | Kept throughout with confidence | Lost | Gained |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3 | 0.7 | 81 | 9 | 89 | 57 | 24 | 32 |
| M3 without gate | 0.5 | 11 | 6 | 13 | 6 | 5 | 7 |
| M2 pilot | 0.7 | 0 | 0 | 0 | 0 | 0 | 0 |

Counts use the same 1,000 OOD-L examples. Lost and gained compare the confidence
readout at step 16 with the raw answer at step 8. Continuous retention requires
success at **every** step from 8 through 16. For M2, the retention fraction is
undefined because the anchor has zero successes. M2 peaked at epoch 24 (4.5%
validation at 0.5 and 9.0% at 0.7). Its low training accuracy of 6% at 0.5
indicates underfitting. This pilot cannot rank the full models.

The gate added 70 correct masks at step eight relative to direct replacement.
At a shared threshold of 0.5 the difference was 66 (77 vs 11). At the calibrated
threshold all 81 original M3 successes failed at step 16 with the raw readout,
and all nine successes there were new. Confidence selection recovered much of
this loss. It also lost 225 ID solutions while gaining 120, and ID scores fell
from 1,150 to 1,045 out of 2,000. A single favorable split cannot establish
that more iterations help. Over steps 8 through 16, 147 OOD-L cases were correct
at least once. This oracle uses labels and cannot be deployed.

See [development counts](development.csv) for calibrated results and
[paired OOD-L transitions](ood_l.csv) for both thresholds. Each row in the
first file records successes out of n. The oracle includes all intermediate
steps. Training and validation examples never enter the development split counts.

## Full-size run, seed 42

The Colab T4 run of 27 December 2026 reversed the pilot. All models use 64 channels, 10,000 training mazes,
50 epochs and their own validation threshold. OOD-L development mazes, out of 1,000:

| Model | Solved at 8 | Solved at 16 | Solved at both | Solved at any step 8 to 16 |
|---|---:|---:|---:|---:|
| M2 | 627 | 464 | 354 | 805 |
| M3 without gate | 572 | 329 | 281 | 649 |
| M3 | 476 | 392 | 316 | 576 |

The gate keeps a larger share of the step-8 answers (66% against 56% for M2) but finds fewer of them. M2
remained the reference. The scores in [full_seed42.csv](full_seed42.csv) were recomputed on CPU from the saved
weights with `python -m report.m3_full`. This is one seed.

## Next comparison

Follow the [notebook instructions](../../notebooks/README.md#m3-answer-memory-experiment).
Code and evaluation are packaged at `fa4d2a5c5104`. The default full run uses
64 channels, 10,000 training and 1,000 validation examples, 50 epochs and a
learning rate of 0.001. Full M3 allocates 78,146 parameters and 137,476,800
convolution MACs at T=8 on 15×15 inputs, about 0.92% more MACs than M2.
These counts exclude normalization, activation, gating and selection overhead.

Compare raw T=8 OOD-L and OOD-LE accuracy, then continuous retention and new
solutions through T=16 at fixed thresholds. Check for ID and size regressions.
Apply both readouts to all models. Include stopping at T=8 as a zero-extra-cost
control that retains every anchor success and gains none. If only confidence
selection helps, attribute the gain to the readout. Test a frozen design with
additional paired seeds and fresh mazes before making a generalization claim.
