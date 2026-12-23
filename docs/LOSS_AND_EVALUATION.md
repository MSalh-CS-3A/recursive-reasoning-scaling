# Proposed loss and evaluation contract — Wilson v2

Status: proposal for the team's review before training. This follows the merged dataset protocol in [Wilson v2](DATASET_PROTOCOL_V2.md), and addresses the decisions underlying issues #3 (evaluation) and #4 (baseline/training). All models use the same target representation, selected training objective and evaluation procedure.

## 1. Prediction task

For input `x ∈ {0,1}^{3×H×W}` (wall, start, goal), the model returns one real logit per raster pixel, `z ∈ R^{1×H×W}`. The target `y` is the binary mask of the unique shortest path including both endpoints. The predicted probability is `p = sigmoid(z)`. The loss operates on the logits for numerical stability.

Write F for traversable cells, M for wall cells, P for the true path. Thus `P ⊂ F` and every wall target is zero.

Wilson v2's measured training-set class counts are:

| Training subset | Maze count | Positive pixels | Free pixels | Wall pixels | Free negatives / positives | All negatives / positives |
|---|---:|---:|---:|---:|---:|---:|
| Smoke, 8 per cell | 32 | 484 | 3,104 | 4,096 | 5.413 | 13.876 |
| Pilot, 250 per cell | 1,000 | 15,024 | 97,000 | 128,000 | 5.456 | 13.976 |
| Full training | 10,000 | 150,402 | 970,000 | 1,280,000 | 5.449 | 13.960 |

These were calculated from the frozen training archive and the deterministic balanced subset policy of `MazeDataset`. An all-background predictor has 93.315% pixel accuracy on full training and zero solved mazes. The positive fraction among free cells also changes across OOD distributions, so compute training weights exclusively from the actual training subset and freeze them for evaluation.

## 2. Training objective

### Reference loss

For one pixel, binary cross entropy on a logit is

`b(z,y) = y softplus(−z) + (1−y) softplus(z)`.

Plain mean BCE over the raster is the literature-aligned control (see Schwarzschild et al., 2021). It includes every pixel and is a simple CPU-overfit sanity check.

### Proposed primary baseline — weighted BCE on free cells plus a wall term

Let `ρ = N_free_negative / N_positive` be fixed from the actual training subset. For each maze, compute:

`L_free = [Σ_{i∈F} (ρ y_i softplus(−z_i) + (1−y_i) softplus(z_i))] / [Σ_{i∈F} (ρ y_i + 1−y_i)]`

`L_wall = [Σ_{i∈M} softplus(z_i)] / |M|`

`L_base = (1−λ_wall) L_free + λ_wall L_wall`.

Average `L_base` over the batch, per maze. Use `torch.nn.functional.binary_cross_entropy_with_logits(reduction="none", pos_weight=ρ)` for the free-cell numerator. Its numerator already applies the positive weight; divide by the explicit sum of target-dependent weights. Normalize each region separately so the large number of walls cannot determine the relative magnitude of the two regions. If a future raster has no walls, define the wall term as zero and use the free loss alone. Current Wilson rasters always contain walls.

Proposed starting value `λ_wall = 0.2`. This allocates one fifth of the objective's coefficients to wall errors while accounting for class imbalance within F. It is a design choice for the initial pilot, subject to validation and team agreement. With zero logits both normalized BCE terms equal `log(2)`, independent of the class ratio. A false positive on a wall retains a loss contribution and fails strict evaluation. The primary prediction uses the raw logits and a threshold, without a post-processing wall mask or path repair.

A numerical PyTorch sanity check on eight archived training examples at zero logits yielded `0.69314718`, with gradients decreasing the loss when path logits increase and when free-negative or wall logits decrease. This verifies the proposed formula at initialization; comparative training performance remains to be measured.

### Optional overlap ablation

Soft Dice on traversable cells:

`L_dice = 1 − (2 Σ_{i∈F} p_i y_i + ε) / (Σ_{i∈F} p_i + Σ_{i∈F} y_i + ε)`, with `ε = 1e−6`.

Compare `L_mix = (1−λ_wall)[(1−γ)L_free + γ L_dice] + λ_wall L_wall` with the base loss, starting with `γ = 0.5`. This changes only the free-cell objective and preserves the wall coefficient. Dice emphasizes overlap; it cannot by itself enforce a connected, branch-free path. Keep the loss ablation small on one reference architecture, using validation. If selected, freeze the preferred loss before comparing models M0/M1/M2. Topology-aware losses (e.g. soft-clDice) are literature-supported optional follow-ups if connectivity errors remain important; their additional complexity is not part of the initial core comparison.

For M0 and M1 apply the selected per-step loss to the final logits. For M2 apply the same loss to each recurrent prediction and average over the training iterations. Equalize the architecture, backpropagation policy and budget for M1/M2 so the supervision schedule is the experimental variable.

## 3. Evaluation: one prediction, one maze

For a prespecified threshold `τ`, set `S = {i: sigmoid(z_i) ≥ τ}`. `τ=0.5` corresponds to thresholding logits at zero. Proposed calibration method: select a single `τ` for each run on the validation split at the training iteration count, from the fixed grid 0.1, 0.2, ..., 0.9. Maximize strict solve rate, break ties with mean IoU, then proximity to 0.5, then the smaller threshold if an exact tie persists. Use the same validation policy and grid for each model. Freeze the selected checkpoint and threshold across every test split and inference budget. Also report the fixed-0.5 result as a common reference if feasible.

### Primary metric: strict maze solve

A predicted binary mask is a valid simple path from the specified start s to goal g if all of the following hold:

1. Every selected pixel is traversable (`S ⊆ F`).
2. Both endpoints belong to S.
3. The induced four-neighbor graph on S is connected.
4. The endpoints have degree 1; every other selected vertex has degree 2. Current samples have distinct endpoints.

A finite connected graph with these degrees is a simple path. Its length is `|S| − 1`. A strictly valid path is optimal when this length equals the BFS distance L.

In Wilson v2, the traversable graph is a tree. Consequently its simple s-to-g path is unique: **strict validity, optimal solve and exact match with the BFS mask are equivalent** for every sample. Use the strict/optimal solve rate (fraction of completely solved mazes) as the headline metric. Keep the validity checks for diagnostics and future cyclic-maze studies. In a cyclic graph, validity and shortest-path optimality are distinct, and a different shortest path can be optimal even if the BFS target mask differs.

The evaluator must inspect the predicted binary mask itself. A BFS on the selected graph can check connectivity; it must never extract or repair a route for the model. A prediction containing the correct route plus an extra branch is a failure.

### Secondary and diagnostic metrics

For each maze, calculate `TP=|S∩P|`, `FP=|S\P|`, `FN=|P\S|`. Include wall predictions as false positives. Macro-average metrics over mazes (equal weight per instance); preserve per-example values.

| Metric | Definition / role |
|---|---|
| IoU (Jaccard) | `TP/(TP+FP+FN)`, reflects partial overlap during refinement |
| Precision / recall | `TP/(TP+FP)` and `TP/(TP+FN)`; empty prediction precision = 0, target always nonempty |
| Dice/F1 | `2TP/(2TP+FP+FN)`; complementary overlap diagnostic |
| Valid / optimal / exact | 0/1 per example; equivalent on this tree dataset |
| Failure flags | wall violation, missing endpoint, disconnection, incorrect selected-node degrees |
| Length ratio | `(number of selected edges)/(L)` among strictly valid paths only; always 1 for v2 |

Failure flags can overlap; report them independently unless a fixed precedence is defined. Pixel accuracy may be retained as a diagnostic and must not determine maze solve rate. Aggregate per split, per difficulty cell, and according to the frozen exact-matched comparison manifest. Preserve the same evaluation examples across models, seeds and inference budgets.

An illustrative calculation on training instance `wilson_v2-15-0000049` (L=18, 19 target pixels) gives:

| Constructed prediction | Pixel accuracy | IoU | Strict solve |
|---|---:|---:|---:|
| Exact target | 100% | 1.000 | 1 |
| Empty prediction | 91.56% | 0.000 | 0 |
| One interior pixel removed | 99.56% | 0.947 | 0 |
| One off-path neighboring branch cell added | 99.56% | 0.950 | 0 |
| One wall pixel added | 99.56% | 0.950 | 0 |

These are artificial edits to a real reference mask, calculated locally before model training. They illustrate why high pixel accuracy or IoU can coexist with an invalid path.

## 4. Iteration-scaling metrics

For a fixed checkpoint and threshold, let `q_i(t)` be the strict-solve indicator of example i after t model iterations. Use the same held-out examples throughout an evaluation sweep.

- Solve curve `S(t) = mean_i q_i(t)`, reported at budgets 1, 2, 4, 8, 16, 32, 64 (larger budgets may be added only as an explicitly labeled experiment). Report IoU at the same budgets to show partial refinement.
- Scaling gain `S(t) − S(T_train)` in percentage points for `t ≥ T_train`.
- First solved iteration `t_i* = min{t : q_i(t)=1}`. Collect every integer iteration to identify the first exact success; if only selected budgets are collected, label it first observed success. Unsolved cases are censored at the maximum budget. Report fraction ever solved, distribution of first success among solved cases and censoring counts.
- Overthinking between two budgets: `Σ_i [q_i(t1)=1 and q_i(t2)=0] / Σ_i q_i(t1)`, when the denominator is nonzero; also report recoveries from unsolved to solved. The oracle best-over-time rate is diagnostic only and is not a deployment stopping rule.
- Relate first-success or solve-rate curves to L, E_min, E_sg/E_gs, E_bi, half_L and D. Use the pre-frozen matched subsets and treat associations as hypotheses about solving strategy.

For checkpoints, prioritize validation strict solve rate; when no cases are solved or rates tie, mean IoU provides a secondary criterion. Log parameters, training time and optimizer updates, inference latency/MACs per budget, and seed-wise results (shared seeds 42, 123, 456 when feasible). Compare compute on common hardware and summarize seed variability. Model/latency experiments will be designed after this contract is agreed.

## References

- Schwarzschild et al. (2021), [Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks](https://proceedings.neurips.cc/paper/2021/file/3501672ebc68a5524629080e3ef60aef-Paper.pdf), mean cross-entropy training.
- Knutson et al. (2024), [On Logical Extrapolation for Mazes with Recurrent and Implicit Networks](https://arxiv.org/abs/2410.03020), exact per-maze accuracy.
- Bansal et al. (2022), [End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking](https://arxiv.org/abs/2202.05826), iteration extrapolation and overthinking.
- [PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html), positive class weighting and numerically stable logits.
- Milletari et al. (2016), [V-Net](https://arxiv.org/abs/1606.04797), Dice-based segmentation objective.
- Shit et al. (2021), [clDice](https://arxiv.org/abs/2003.07311), connectivity-aware segmentation loss.
