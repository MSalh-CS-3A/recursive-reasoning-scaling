# Literature verification and related work — Research B (issue #10)

Initial notes by Mohamed Chebli; expanded following literature review (26 December 2026). This is a research record supporting issue #10 and the final report, not a new experimental protocol. Our research question is whether a small weight-shared CNN can improve maze solving through extra inference iterations, and how its supervision schedule affects generalization and stability.

## 1. Reference and evidence map

The [reading list](../papers/README.md) contains the source links and [references.bib](../papers/references.bib) contains citation metadata. The versions below identify the texts used for this review; prefer the published record where available. An arXiv identifier confirms the existence of a manuscript, not the validity of every claim or its peer-review status.

| Citation key | Work and publication status | Evidence reviewed | Relevance |
|---|---|---|---|
| Schwarzschild2021 | Schwarzschild et al., *Can You Learn an Algorithm?*, NeurIPS 2021; [arXiv:2106.04537v2](https://arxiv.org/abs/2106.04537v2) | [Proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/3501672ebc68a5524629080e3ef60aef-Paper.pdf), ``2–4 | E1/E2/E4: weight tying and extrapolation |
| Bansal2022 | Bansal et al., *End-to-end Algorithm Synthesis with Recurrent Networks: Extrapolation without Overthinking*, NeurIPS 2022; [arXiv:2202.05826v3](https://arxiv.org/abs/2202.05826v3) (the arXiv title additionally says “Logical”) | [Proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/7f70331dbe58ad59d83941dfa7d975aa-Paper-Conference.pdf), ``3–5, Algorithm 1, Figs. 4/6 | E2/E3/E4: recall, progressive loss, overthinking |
| Knutson2026 | Knutson et al., *On Logical Extrapolation for Mazes with Recurrent and Implicit Networks*, AAAI 2026; initial preprint 2024, [arXiv:2410.03020v2](https://arxiv.org/abs/2410.03020v2) (2025); [DOI](https://doi.org/10.1609/aaai.v40i27.39424) | [Full text](https://arxiv.org/html/2410.03020v2), ``2–6 and App. A/D; [AAAI PDF](https://ojs.aaai.org/index.php/AAAI/article/download/39424/43385) | E4/E5: multiple OOD axes, strict optimality, dynamical behavior |
| Lee2015 | Lee et al., *Deeply-Supervised Nets*, AISTATS 2015 | [PMLR record](https://proceedings.mlr.press/v38/lee15a.html), [PDF](https://proceedings.mlr.press/v38/lee15a.pdf), abstract/introduction | E3: auxiliary objectives at intermediate representations |
| Kaya2019 | Kaya et al., *Shallow-Deep Networks: Understanding and Mitigating Network Overthinking*, ICML 2019 | [PMLR record](https://proceedings.mlr.press/v97/kaya19a.html), [PDF](https://proceedings.mlr.press/v97/kaya19a/kaya19a.pdf), abstract/``2,5 | E4: harmful versus unnecessary extra depth |
| Anil2022 | Anil et al., *Path Independent Equilibrium Models Can Better Exploit Test-Time Computation*, NeurIPS 2022; [arXiv:2211.09961v1](https://arxiv.org/abs/2211.09961v1) | [Proceedings record](https://proceedings.neurips.cc/paper_files/paper/2022/hash/331c41353b053683e17f7c88a797701d-Abstract.html), [PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/331c41353b053683e17f7c88a797701d-Paper-Conference.pdf); Knutson `3 for its maze checkpoint | E4: dependence on initial state and attractor behavior |
| HRM2025 | Wang et al., *Hierarchical Reasoning Model*, first posted 2025; [arXiv:2506.21734v4](https://arxiv.org/abs/2506.21734v4) (2026 revision) | [Full text](https://arxiv.org/html/2506.21734v4), architecture, approximate-gradient and supervision sections | E8 (optional): hierarchical recurrence |
| TRM2025 | Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks*, [arXiv:2510.04871v1](https://arxiv.org/abs/2510.04871v1) (2025) | [Full text](https://arxiv.org/html/2510.04871v1), Fig. 3, ``4–5, Tables 1/4 and hyperparameters | E3/E8: supervision and iterative refinement, not equivalent to M2 |
| Krishna2026 | Krishna et al., *When Recursive Models Finish Computing*, [arXiv:2609.26487v1](https://arxiv.org/abs/2609.26487v1), preprint | [Full text](https://arxiv.org/html/2609.26487v1), main completion analysis and Apps. D/K | E4: solve-aligned dynamics and lost successes |
| Shakhvalieva2026 | Shakhvalieva et al., *What Limits Recursive Reasoning Models: Optimization, Architecture and Test-Time Scaling*, [arXiv:2609.39967v1](https://arxiv.org/abs/2609.39967v1), preprint | [Full text](https://arxiv.org/html/2609.39967v1), ``3–5, Figs. 4–6, Table 3 | E2/E3/E6: controlled ablations and optimization stability |
| Glass2026 | Glass et al., *Simpler Tiny Recursive Models (STRM)*, [arXiv:2611.23677](https://arxiv.org/abs/2611.23677), candidate preprint | **Abstract/index only**: title, authors, identifier and abstract corroborated; direct text/PDF retrieval failed during review. Version and detailed protocol remain unverified. | Optional architectural context; do not rely on unverified full-text claims |
| Gao2025 | Gao et al., *Universal Reasoning Model*, [arXiv:2512.14693v3](https://arxiv.org/abs/2512.14693v3) (2025) | Abstract/metadata only in this review | Optional: recurrent inductive bias, local mixing and truncated gradients |

HRM, TRM and URM are cited through their identifiable arXiv versions here; an affiliation is not a publication venue. No conference publication is asserted for them without a verified proceedings record. The three 2026 preprints should be treated as provisional evidence, not established universal laws.

## 2. The closest maze-solving work: protocols, evidence and limits

### 2.1 Schwarzschild et al. (2021): weight sharing and extra iterations

**Protocol.** The maze benchmark uses DFS-generated 9×9 rasters for training (50,000) and 13×13 for testing (10,000). The networks are fully convolutional residual models; a recurrent model reuses a four-convolution module, whereas the same-effective-depth feedforward control has separate weights. The maze experiments use 512 hidden channels. A maze counts as solved when the predicted binary mask matches the shortest-path target.

**Evidence.** Their `4.2/Table 2 compares feedforward and recurrent variants at several effective depths, with the recurrent variants performing better on the larger mazes. With 20 training iterations, increasing inference to 25 iterations yields over 70% test accuracy in the reported setting (Fig. 6). These observations motivate E2 and E4, not a guarantee that any shared CNN can extrapolate.

**Limits and our difference.** Size changes alongside other properties of the generated mazes. We study fixed-size difficulty shifts as well as size. The original models are substantially wider and their per-step convolution count differs from ours. A graph path length is not a spatial receptive-field diameter: a winding path may be long while its endpoints are spatially close, and a global spatial receptive field is not sufficient for reliable algorithmic extrapolation. Avoid claiming that a feedforward CNN necessarily fails at a specific graph path length. Extra computation can be unproductive or destructive; Kaya et al. (2019) studied overthinking earlier in feedforward classification, and Bansal et al. (2022) specifically studied recurrent extrapolation failures.

### 2.2 Bansal et al. (2022): recall and progressive training are separate interventions

**Protocol.** The maze models train at 9×9 and are evaluated, among other sizes, at 59×59 and 201×201. The principal maze ablations compare a maximum training horizon of 30 recurrent steps, fixed-depth controls, recall versus no recall, and the progressive objective. Recall concatenates the original input with the evolving representation. It prevents loss of access to the input, not necessarily drift of the latent state. M1/M2 share this broad design principle but use a smaller/different CNN.

**Progressive training (Algorithm 1, `3.2).** Let `m` be the maximum training horizon and `f_θ` the recurrent update with input recall. Draw integers `n ~ Uniform{0,...,m-1}` and `k ~ Uniform{1,...,m-n}`. Generate `h_n` without tracking its gradient, detach it, then differentiate through the next `k` updates. Combine this branch with the full `m`-step final loss:

$$
\mathcal L_{\mathrm{Bansal}} =
(1-\alpha)\ell(g(h_m),y)
+\alpha\ell(g(f_\theta^{k}(\operatorname{stopgrad}(h_n),x)),y).
$$

Here the exponent denotes repeated recurrence with fixed input, not exponentiation of weights. The two branches are combined for an optimizer update; the first branch's gradient covers the complete horizon, the progressive branch's covers only the sampled suffix. This is neither uniform supervision of all outputs nor a proof of convergence to a fixed point.

**Evidence.** Fig. 4/`4 reports about 97% mean maze accuracy with recall and progressive loss versus 83% with recall alone in the 59×59 experiment; the best maze setting uses `m=30` and `alpha=0.01`. They also report 74% solve accuracy on 100 mazes of size 201×201. The published 801×801 example is an illustration, not a population accuracy estimate. Section 5 examines overthinking and the importance of recall at extended inference horizons.

**Limits and our difference.** Our M1/M2 both use recall, full BPTT and `T_train=8`; neither implements their random detached suffix. Their protocol, model capacity, data distribution and computational budgets differ. M2 therefore tests a simpler temporal supervision ablation; it is not a progressive-loss reproduction. If more iterations fail in our setting, this is compatible with the literature: recall is not a guarantee, and the learned update has not been explicitly trained to preserve solutions indefinitely.

### 2.3 Knutson et al. (2024 preprint; AAAI 2026): robustness beyond grid size

**Protocol.** The authors re-evaluate DT-Net (Bansal) and PI-Net (Anil) checkpoints, each with about 0.78M parameters and originally trained on 50,000 9×9 acyclic DFS mazes with a dead-end start. They vary raster size, start-node degree (by relaxing the dead-end-start condition), and percolation (introducing cycles). For the size sweep they use 100 mazes per odd size 9, 19, ..., 99, with up to 3,000 iterations; more diversified training and convergence analyses are also studied. Their success metric awards a solution if it is a valid minimum-length path, allowing a different optimum when cycles create multiple shortest routes (`2.1).

**Evidence.** Their size sweep confirms strong extrapolation under the original structural assumptions. Yet on 9×9 mazes, relaxing the start condition lowers accuracy from 100% to 72% for DT-Net and 94% for PI-Net; more steps do not fix every failure. DT-Net agrees with the output of dead-end filling on 98.8% of 143,000 mazes with varying sizes/percolation (`5). It nevertheless fails on some instances where the classical algorithm would succeed. The recurrent state can display cyclic behavior even when the readout is correct. Diversifying training data improved some failure modes but did not necessarily improve size extrapolation.

**Limits and our difference.** The paper supports a multidimensional view of difficulty, not our specific `(L,E_min)` definition. Wilson v2 uses only trees, with a different generator, endpoint policy and raster convention; it does not test robustness to cyclic mazes. The exact-match/strict-valid/optimal metrics coincide only because each current test graph has a unique path. In general they must be separated. We should not attribute unsupported wall-following behavior or conclude that our network has learned BFS or dead-end filling purely from its correlations with difficulty.

### 2.4 Other foundations for supervision and dynamics

- **Lee et al. (2015)** attach auxiliary classification objectives to intermediate layers to improve learning and representation quality. M2 similarly supervises intermediate readouts, but our readout and transition weights are shared across the recurrent depth and the task is structured prediction, not image classification. This paper motivates supervision without conflating it with TRM.
- **Kaya et al. (2019)** study instances correctly classified by an internal classifier but lost at later layers, distinguishing unnecessary computation from destructive computation. They examine confidence-based early exits on classification data. This is a conceptual antecedent to our lost-solution metric; their exit policy is not a validated maze stopping rule.
- **Anil et al. (2022)** connect better extrapolation in equilibrium models with paths from different initial states approaching the same attractor, including possible periodic behavior. Knutson's `3 describes PI-Net's mixed zero/random initialization and variable solver budgets. M1/M2 are explicit finite-unroll networks, not equilibrium solvers; fixed-point convergence or path independence must be measured rather than assumed.

## 3. HRM/TRM and newer recursive-model evidence

### 3.1 What is different from our intermediate supervision?

Write the M1/M2 transition as `h_(t+1) = h_t + F_θ([h_t,x])` with a shared readout `g_φ`. For a training horizon `T`:

$$
\mathcal L_{\mathrm{M1}}=\ell(g_\phi(h_T),y),\qquad
\mathcal L_{\mathrm{M2}}=\frac{1}{T}\sum_{t=1}^{T}\ell(g_\phi(h_t),y).
$$

The comparison uses the same per-step objective, not necessarily plain BCE. In the reference #20 configurations `T=8`, width 64, and the base loss is weighted free-cell BCE plus a separately normalized wall term (wall coefficient 0.2; class weights computed only from the training subset). The temporal averaging is uniform; the per-pixel loss is weighted. See [loss/evaluation contract](LOSS_AND_EVALUATION.md) and [model interface](MODEL_INTERFACE.md).

| Dimension | HRM (Wang et al.) | TRM (Jolicoeur-Martineau, Fig. 3) | M1 / M2 (reference #20 design) |
|---|---|---|---|
| State and update | High/low states, separate modules at different rates | A solution state `y` and reasoning state `z`, one shared network, nested recurrence | One spatial state, one shared residual CNN, simple iteration |
| Differentiated horizon | Earlier updates without gradients; last application of each module differentiated | `T-1` inner refinement cycles without gradient, final cycle differentiated; `n+1` applications in differentiated cycle (default `n=6,T=3`) | Full BPTT through all eight recurrent updates |
| Supervision | Multiple supervision rounds, state carried and detached between rounds | Multiple rounds (cap 16); state carried and detached; task and learned halt losses | One forward trajectory per batch; only final output (M1) or mean of all readout losses (M2) |
| Optimization | Update parameters per supervised round | Update parameters per supervised round, EMA of weights (0.999); halting objective | Single optimizer update per batch; no EMA or adaptive halt |
| Model size | Reported 27M | 7M for attention models; size varies with task/model (e.g. 5M MLP on Sudoku) | 77,441 for the reference width-64 M1/M2 |
| Iteration meaning | Nested module applications and supervision rounds | Nested updates and supervision rounds; counts cannot be equated to CNN steps | One shared residual block per counted iteration |

The project isolates the temporal objective by using the same architecture, base loss, dataset, gradient horizon and training budget for M1 and M2. It does **not** hold the numerical gradients or wall-clock training cost identical: supervising every readout adds loss computations and gradient paths. Report actual training costs and the fixed validation-selection policy for paired seeds. Similar inference MACs at the same budget do not imply identical training compute.

**Benchmark context.** TRM's `5/Table 4 reports 85.3% Maze-Hard accuracy for its 7M attention model versus 74.5% for HRM. Maze-Hard uses 1,000 training and 1,000 test 30×30 mazes with shortest-path length above 110, plus eight dihedral augmentations per example. The TRM setup uses AdamW, batch 768, 16 maximum supervision rounds and reports running Maze-Hard on four L40S GPUs for under 24 hours. It is not a direct comparison with our Wilson splits, T4/CPU resources, metric or parameter budget. The TRM MLP variant was not successful on Maze-Hard (Table 4); conclusions about one architecture on Sudoku do not automatically transfer to spatial mazes.

### 3.2 Krishna et al. (2026): when does the computation finish?

**Main experiment.** On 1,000 hard Sudoku instances, extended recurrence from a nominal 16 to 512 steps raises cumulative exact-solve rates from 59.2% to 87.5% (attention) and 74.4% to 91.9% (MLP). The first successful outputs coincide with reduced latent motion; directional perturbation/Jacobian analyses show contraction along the observed trajectory even where other directions can expand. This is an empirical dynamical property of the tested checkpoints, not proof of global contractivity or convergence for our model.

**Direct maze evidence (Appendix K, Table 9/Fig. 13).** In a 1,000-maze Maze-Hard control with an attention checkpoint, nominal horizon 16:

| Quantity | Count or rate |
|---|---:|
| Exact match at least once within all 16 steps | 806/1,000 |
| Exact match at step 16 | 788/1,000 (78.8%) |
| Valid path at step 16 | 979/1,000 (97.9%) |
| Valid non-matching paths as short as the reference | 75 |
| Valid but longer paths | 116 |
| Earlier exact matches lost by step 16 | 18 |

The authors distinguish partial overlap from structural validity and use higher-precision replay to resolve small latent updates. These counts show why instantaneous and cumulative success differ, and why exact match may undercount valid or equally optimal answers in a non-tree setting. The appendix does not establish whether mazes still unresolved at 16 would be solved with 512 steps. Our tree benchmark makes the three strict per-maze correctness indicators equivalent, but retains all checks. No inference-time repair is allowed.

### 3.3 Shakhvalieva et al. (2026): optimization and compute limits

The preprint controls architectural and optimization choices within a unified six-domain pipeline. Section 5.1 varies the differentiated horizon while keeping forward computation fixed on Arithmetic: the tested intermediate horizon reaches 71.16% OOD accuracy, compared with 17.88% for another horizon that differentiates the same number of module applications. Thus the placement of gradients matters, not just their count. Section 5.2 compares physical batch versus gradient accumulation on Game of Life; equal effective batch size does not imply identical behavior in their experiments. Section 5.3 finds that shared versus separate timescale modules is task-dependent. Section 5.4 reports seed stability under cumulative stabilization ablations on Game of Life and Sudoku; `5.5 shows limited additional inference-compute gains on Maze in this setup.

These results motivate controlled comparisons and reporting of negative results. The ablations are task-specific and often performed on larger token-based networks, not our CNN; they do not justify changing our gradient horizon, batch size or state update without a separate validation-based experiment. The preprint's recipe is not a universal optimal training setting.

### 3.4 STRM and URM: architectural context, not reproductions

The STRM abstract describes an explicitly simplified single-state update, with channel-dependent exponential moving updates, jittered rates during training and readout restricted to slower channels. It reports a matched-compute comparison to TRM on Maze-Hard. These state-update averages are distinct from EMA of trained model weights. M1/M2 do not have these mechanisms. Because full-text access failed at review time, detailed experimental results, gradients, revisions and code availability should be checked before citing them beyond the abstract.

The URM abstract describes a looped Universal Transformer with local convolution and truncated backpropagation. Its ARC-AGI results motivate study of recurrent inductive biases; they are not direct evidence that our local convolutional architecture is optimal for mazes.

## 4. Implications for the shared experimental protocol

### 4.1 Difficulty controls and identifying a possible learned strategy

The frozen [Wilson v2 dataset](DATASET_PROTOCOL_V2.md) defines `L=d(s,g)` in raster edges, `E_sg=W_sg-L` with `W_sg` counting complete BFS distance layers strictly before the target, and `E_min=min(E_sg,E_gs)`. The latter is invariant under endpoint exchange. The train/validation/ID test occupy four low/medium cells of the 15×15 grid; the other five cells form fixed-size OOD-L, OOD-E and OOD-LE. The split sizes are 10,000 train, 1,000 validation, 2,000 ID test, 1,000 OOD-L, 1,000 OOD-E and 500 OOD-LE; the two larger tests contain 1,000 examples each, changing both size and natural difficulty distribution. The 17,500 instances are topology-disjoint under the dataset's symmetry policy. The fixed-size dataset is reweighted by balanced difficulty-cell quotas, so results are conditional on that design.

| Candidate descriptor | Algorithmic interpretation (hypothesis, not measured neural cost) |
|---|---|
| `L` | Sequential single-ended propagation depth |
| `half_L` | Indicative bidirectional propagation depth |
| `E_sg,E_gs,E_min` | Directional/best-endpoint BFS extra exploration work |
| `E_bi` | Additional exploration work under the protocol's bidirectional search definition |
| `D` | Maximum distance of an off-path cell from the solution path; number of synchronous leaf-removal rounds with endpoints protected |

Use the pre-frozen exact matched comparisons on common support to isolate changes in one descriptor/size while holding the specified other descriptors fixed. Other geometric/topological variables (including endpoint degrees and `D`) can still differ, and correlations among descriptors are constrained by tree size. Report counts and variability by seed. Compare trajectories with those of candidate graph algorithms if practical; agreement in first-success correlations alone cannot identify an internal algorithm. Cases never solved within the horizon are right-censored: correlations restricted to solved cases may be selection-biased and must be labeled.

### 4.2 Success, lost solutions and latent-state stability are different

For fixed checkpoint and validation-selected threshold, let `C_i(t)` indicate a strict success for maze `i` at iteration `t`. Define:

$$
S(t)=\frac1N\sum_i C_i(t),\qquad
S_{\mathrm{ever}}(t)=\frac1N\sum_i \mathbf{1}\{\exists u\le t:C_i(u)=1\}.
$$

The cumulative metric above requires evaluating every integer iteration; when only selected budgets are inspected, label it “ever solved on sampled budgets”. First exact success is the smallest successful integer iteration; never-solved cases are censored at the maximum horizon. A large cumulative rate is an **oracle diagnostic**, not the accuracy of a deployable halting policy.

$$
O(t_1,t_2)=
\frac{\sum_i C_i(t_1)(1-C_i(t_2))}
{\sum_i C_i(t_1)},\quad t_2>t_1
$$

Report the denominator, lost count, and new successes; report the rate as undefined if no maze was correct at `t_1`. Anchoring `t_1=T_train` answers a different question from whether a maze ever loses its first success (which can occur before or after that anchor). An aggregate drop alone does not reveal how many solved examples were lost or recovered.

The stability of a binary output, the stability of continuous logits, and the stability of the hidden state are not equivalent. As a **candidate diagnostic**, relative state motion could be measured by

$$
r_i(t)=\frac{\|h_{i,t+1}-h_{i,t}\|_2}{\|h_{i,t}\|_2+\epsilon}.
$$

Use the same examples, precision and checkpoint; compare solve-aligned trajectories for persistent successes, lost successes and unresolved examples. Check absolute norms and successive/lagged changes before suggesting divergence or a cycle. Small relative motion alone is not proof of convergence, and an unchanged output does not imply a fixed latent state. Under the residual update, a fixed state requires `F_θ([h*,x])=0`. Neither M1 final-only nor M2's finite-horizon mean loss explicitly imposes this equation.

### 4.3 Scientific positioning and open questions (no new runs authorized here)

The literature already establishes recurrent maze solving, intermediate objectives and inference-time extrapolation in selected settings, so architecture novelty or generic algorithm-learning claims would be weak. Our potential contribution is a reproducible, small-scale controlled study of whether weight tying and temporal supervision affect accuracy and stability **under fixed-size, symmetric algorithmic difficulty contrasts**, with separate parameter/compute matching and strict unmodified-path evaluation.

- **H1/E2:** compare M0-Params and M0-Compute separately against M1. Matched inference MACs and matched parameter counts answer different questions.
- **H2/E3:** isolate M1 versus M2 using paired seeds, the same data and full BPTT; document actual training work and use the same validation policy. Report failure as well as early success.
- **H3/H4/E4/E5:** test the same frozen checkpoints at prespecified inference budgets, including above the training horizon. Distinguish net accuracy change, cumulative successes and lost solutions; analyze difficulty dependence using the frozen matched contrasts.
- **Deferred questions for joint planning:** Can we characterize the observed dynamics from existing checkpoints before considering new training? Would random-horizon progressive supervision or a controlled state-update ablation improve stability at a comparable budget? These are possible follow-ups motivated by the papers, not adopted experiments, changes to #20, or claims of mechanism.

Keep model selection, threshold selection and ablation decisions on validation; previously evaluated test splits are not a tuning set. If a new exploratory study is designed after inspecting test results, report it as exploratory and agree on an independent confirmation protocol before interpreting it as confirmatory. Do not assert a learned classical algorithm or universal extrapolation from a single seed, high IoU, correlation, or selected examples. This PR changes documentation only; it neither reports new neural results nor changes the existing training or evaluation protocol.

## 5. Draft related-work narrative for the final report

Weight-shared recurrent convolutional networks provide additional sequential computation without increasing the number of learned parameters. Schwarzschild et al. (2021) showed that recurrent models trained on small algorithmic tasks could benefit from additional inference steps, including on larger mazes. Bansal et al. (2022) addressed degradation at extended horizons with input recall and a progressive objective that samples detached partial trajectories. Intermediate supervision also has a broader history in deep networks (Lee et al., 2015), while the loss of initially correct outputs was studied by Kaya et al. (2019). Anil et al. (2022) linked improved extrapolation in equilibrium models with path-independent dynamics. Knutson et al. (2026) showed that extrapolation by size need not transfer to changes in structural properties such as endpoint degree and cycles, and that correct predictions need not coincide with fixed latent states.

HRM (Wang et al., 2025) and TRM (Jolicoeur-Martineau, 2025) demonstrate more elaborate recursive refinement with different gradient horizons and training schedules. Rather than reproducing these systems, we use a single shared spatial CNN and compare final-only supervision with an average of per-step losses under full BPTT. Recent preprints on completion dynamics (Krishna et al., 2026) and optimization (Shakhvalieva et al., 2026) further motivate distinguishing first success from durable correctness and controlling the training and inference budgets. We focus on fixed-size and larger-grid Wilson mazes with explicit symmetric difficulty descriptors and strict per-maze evaluation. Our experiments examine when additional computation helps or harms, not whether a new architecture achieves state of the art.

The final 6–8 page report should prioritize the closest maze and supervision references; keep extended modern-architecture context in this research record. The draft contains no result claims for our models.
