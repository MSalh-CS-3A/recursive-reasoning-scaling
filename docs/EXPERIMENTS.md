# Experimental protocol (proposed v0)

## Data
Use odd-sized raster grids. Generate connected perfect mazes, select start/goal, and compute shortest paths with BFS on the four-neighbor unweighted raster graph. Store x float32 [3,H,W] (wall, start, goal masks), y binary [1,H,W] including endpoints. Record generator seed, maze topology hash, start/goal, path length in edges, branch count, dead ends, Manhattan distance and detour ratio. Split by topology to prevent the same maze appearing in different splits even with different endpoints. Freeze manifests; no test tuning.

The active [Wilson v2 dataset protocol](DATASET_PROTOCOL_V2.md) defines difficulty as `(L, E_min)`, where `E_min = min(E_sg, E_gs)` is the smaller off-path exploration count from the two endpoints. It also stores directional E, bidirectional exploration E_bi, half_L and pruning depth D for algorithmic analysis. The frozen dataset has 10,000 training, 1,000 validation, 2,000 ID test, 2,500 fixed-size OOD test and 2,000 larger-size test instances (1,000 each at 21x21 and 31x31). Train and validation use the four low/medium L and E_min cells (15x15). Use the frozen exact-matched contrasts to control L, E_min or both in size comparisons, alongside the per-cell and per-split metrics. Use deterministic balanced subsets for the pilot (1,000 train, 200 validation) and smoke test (32 train). Keep all test predictions reserved until model configuration and thresholds are selected.

## Models
- M0: fully convolutional feedforward residual CNN, no weight tying. Match parameter count to recurrent model within documented tolerance; additionally design compute-matched variant.
- M1: h0 initialized from x (or zeros; fix choice), h[t+1]=h[t]+f_theta(h[t],x), logits[t]=g_phi(h[t]). Input reinjection each step. Shared block and head. Final-only BCE loss.
- M2: exact same architecture and unroll/backprop policy as M1, average BCE across steps. This is simplified deep supervision, not exact TRM training. Use identical class weighting computed from the actual training subset; consider the whole-raster and free-cell ratios, and choose a wall handling policy before training. Discuss BCE weighting and BCE + Dice before selecting a loss. Test unweighted if time.
- M3 optional: TRM-inspired two latent states (solution/reasoning), document update schedule and supervision/truncation separately.

Initial proposal: hidden 64, two 3x3 conv layers per recurrent block, ReLU, AdamW lr 0.001, batch 64, train iterations 8, max epochs 50, seeds 42/123/456. Pilot reduce dimensions/batch if needed. First overfit 32 examples. Use validation-based selection, same selection budget and logged optimizer updates/sample counts. Keep BPTT full for first M1/M2 comparison; truncation later only if necessary, equally applied.

## Evaluation
See the [proposed loss and evaluation contract](LOSS_AND_EVALUATION.md) for the mathematical definitions and validation/calibration policy under team review.

Threshold logits at zero (probability 0.5) unless selected on validation. Strict validity: all selected cells traversable, endpoints included, connected selected graph, endpoint degree one, interior degree two, no extra components/branches/cycles. Handle start=goal explicitly or exclude during generation. Exact match, IoU, strict solve rate, optimal solve rate (valid and path length equals BFS length), length ratio among valid paths. Do not repair masks with BFS. A separate permissive connectivity metric may be reported but not called strict solve rate.
Record params, estimated FLOPs/MACs with convention, measured wall-clock latency (warmup, synchronization, same hardware/batch/precision), peak device memory and training time. CPU/GPU timings not directly interchangeable.

## Experiments
E1 baseline M0; E2 weight tying M0 vs M1 (parameter-matched and compute-matched separately); E3 M1 vs M2 supervision ablation; E4 freeze checkpoint and evaluate T_test=1,2,4,8,16,32,64 with T_train=8; E5 fixed-size harder OOD and larger-grid extrapolation (21x21, 31x31), including matched contrasts; E6 compute/parameter frontier; E7 T_train sensitivity (optional); E8 two-state variant; E9 adaptive stopping (optional). Evaluate same examples across iterations, track correct-to-incorrect transitions and first success (oracle diagnostic, not deployable stopping). Relate first-success iterations to L, E_min, both directed E values, E_bi and D to test the solving-strategy hypotheses. Plot solve rate vs iterations and latency by split, show examples of refinement/failure. Three training seeds for main comparisons when feasible; mean and spread across seeds, disclose sample counts. No fictional results.

## Run record
Record run ID, commit SHA, config, dataset manifest/hash, seed, device, software versions, optimizer steps, training time, checkpoint selection, evaluation thresholds and metrics. Keep test locked until configuration choices finalized. Save per-example diagnostics outside Git; commit aggregate tables and figure scripts.

## Resource contingency
See COMPUTE.md. All experiments must support CPU and CUDA. Measure a pilot on actual hardware before committing to dataset size, hidden width, steps, batch size or seed count. If compute is limited, prioritize M0/M1/M2 on fixed-size ID/OOD with a single initial seed, then repeat core comparisons as feasible. Apply resource-driven changes equally to compared models and record deviations; never imply a one-seed pilot establishes robustness.
