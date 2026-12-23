# Research context

## Declared scope
CentraleSupélec Deep Learning Mention AI, 2026–2027; team Mohamed Salh and Mohamed Chebli. French title: *Calcul itératif et généralisation de petits réseaux neuronaux pour la résolution de labyrinthes.*

Investigate under what conditions a weight-shared network can improve predictions by executing additional iterations, notably on harder instances than training. Generate synthetic mazes with exact shortest-path solutions and independent train/validation/test sets. First explore several grid sizes and generator distributions, then begin learning experiments at a fixed grid size, controlling difficulty by optimal path length and symmetric off-path BFS exploration (L, E_min). See [the Wilson v2 dataset protocol](DATASET_PROTOCOL_V2.md). Compare direct prediction, recurrent refinement, final-only vs multi-step supervision, and test-time iteration counts beyond training. Measure solved mazes, validity, optimality, runtime and memory. Distinguish parameter-matched and compute-matched comparisons; repeat main experiments with multiple initializations. Compute is not confirmed: local CPU or Google Colab T4 if allocated. L4 is not assumed.

## Course requirements
Final deadline 2026-12-31; report PDF 6–8 pages plus references, code/data links, official template. Written exam 2026-12-18. Report: abstract <300 words, introduction, related work (~5 relevant papers), formal approach, experimental protocol, quantitative and qualitative results, critical discussion, conclusion and references. Instructor encourages quick functional baseline and progressively harder experiments; existing code is allowed but adaptation or rigorous new evaluation is expected. Keep data and checkpoints outside Git. Source: course Introduction slide 23–24 and project slides 3–9, 12; original course slides not redistributed here.

## Scientific positioning
Recurrent maze solving and inference extrapolation already exist in literature. Our contribution is a controlled small-scale analysis of when scaling helps/fails, especially the effect of intermediate supervision. HRM uses hierarchical states at different update rates; TRM motivates simpler iterative refinement with latent reasoning and solution states. Our initial CNN recurrence is inspired by these ideas but is not an exact reproduction.

Hypotheses: H1 weight tying may improve generalization vs feedforward; H2 intermediate supervision may improve iterative refinement; H3 more inference iterations may help OOD; H4 saturation or overthinking may appear. These are hypotheses, not established results.

## Scope guardrails
Minimum viable project M0/M1/M2, same-size ID/OOD and iteration sweep. Larger grids, two-state TRM-inspired model, adaptive halting are optional. No need to beat published SOTA. Negative results are valid if rigorously measured. See EXPERIMENTS.md for proposed implementation details.
