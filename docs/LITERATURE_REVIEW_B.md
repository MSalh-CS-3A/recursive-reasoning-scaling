# Literature verification and Related Work notes — Research B (Issue #10)

Prepared by Mohamed Chebli (Research B: learning, supervision, algorithmic extrapolation and overthinking) to support issue #10 and the Related Work section of the final report.

All arXiv identifiers listed in [papers/README.md](../papers/README.md) and [docs/MAZE_DIFFICULTY.md](MAZE_DIFFICULTY.md) have been verified against public arXiv records.

---

## 1. Verified reference table

| Short key | Authors & Year | Venue / Identifier | Verified core focus | Experiment motivated in our project |
|---|---|---|---|---|
| **Schwarzschild2021** | Avi Schwarzschild, Eitan Borgnia, Arjun Gupta, Furong Huang, Uzi Vishkin, Micah Goldblum, Tom Goldstein (2021) | NeurIPS 2021 · [arXiv:2106.04537](https://arxiv.org/abs/2106.04537) | Weight-tied recurrent ResNets trained on easy algorithmic instances (prefix sums, mazes, chess) extrapolate to harder/larger instances by running more test-time iterations; first documents performance degradation at very high iteration counts. | **E1, E2, E4:** baseline M0 vs weight-tied M1 and test-time iteration sweep ($T_{\text{test}} > T_{\text{train}}$). |
| **Bansal2022** | Arpit Bansal, Avi Schwarzschild, Eitan Borgnia, Zeyad Emam, Furong Huang, Micah Goldblum, Tom Goldstein (2022) | NeurIPS 2022 · [arXiv:2202.05826](https://arxiv.org/abs/2202.05826) | *End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking.* Introduces **recall (input reinjection)** at every recurrent step and **progressive / random-depth training** to mitigate overthinking and scale to much larger mazes. | **E2, E3, E4:** input reinjection `[h, x]` in M1/M2, overthinking measurement (`correct → incorrect` from $T_{\text{train}}$ to $T_{\text{test}}$). |
| **Knutson2024** | Brandon Knutson, Amandin Chyba Rabeendran, Michael Ivanitskiy, Jordan Pettyjohn, Cecilia Diniz-Behn, Samy Wu Fung, Daniel McKenzie (2024) | Preprint / AAAI · [arXiv:2410.03020](https://arxiv.org/abs/2410.03020) | *On Logical Extrapolation for Mazes with Recurrent and Implicit Networks.* Shows that grid size alone hides failure modes: recurrent/implicit maze solvers can exhibit goal misgeneralization, limit cycles in latent dynamics, and sensitivity to start degree and cycles. Uses strict per-maze exact accuracy. | **Dataset Wilson v2 & E5:** controlling fixed-size difficulty `(L, E_min)` beyond size alone, strict exact-path validity without BFS repair, checking algorithmic descriptors (`L, E_min, E_bi, D`). |
| **HRM2025** | Guan Wang, Jin Li, Yuhao Sun, Xing Chen, Changling Liu, Yue Wu, Meng Lu, Sen Song, Yasin Abbasi Yadkori (2025) | Sapient Intelligence · [arXiv:2506.21734](https://arxiv.org/abs/2506.21734) | *Hierarchical Reasoning Model (HRM).* Two coupled recurrent modules updating at fast and slow timescales with one-step gradient approximation, targeting hard reasoning puzzles (Sudoku, mazes, ARC-AGI). | Scientific positioning (multi-timescale recurrence contrasted with our single-state CNN). |
| **TRM2025** | Alexia Jolicoeur-Martineau (2025) | Samsung SAIL Montréal · [arXiv:2510.04871](https://arxiv.org/abs/2510.04871) | *Less is More: Recursive Reasoning with Tiny Networks.* Simplifies HRM to a single tiny 2-layer network (~7M params) maintaining two states (latent reasoning `z` and current solution `y`), trained with **deep supervision** across detached/multi-step refinement cycles and EMA/halting. | **E3 (motivation) & optional E8:** inspires iterative refinement and intermediate supervision, while requiring clear distinction from our simplified loss. |
| **Krishna2026** | Hare Krishna, Shubham Singh, Stephen Ebert, Hao-Yu Sun (2026) | Preprint · [arXiv:2609.26487](https://arxiv.org/abs/2609.26487) | *When Recursive Models Finish Computing.* Analyzes post-solution latent dynamics of TRMs; introduces trajectory-conditioned anisotropic stability explaining how states settle and contract once a puzzle is solved even when local Jacobians have expanding directions. | **E4 / Issue #7:** motivates tracking stability after first success (`first_exact_success` vs `overthinking_from_train`). |
| **Shakhvalieva2026** | Yuliana Shakhvalieva, Dmitrii Kharchev, Viacheslav Bezrukov et al. (2026) | Preprint · [arXiv:2609.39967](https://arxiv.org/abs/2609.39967) | *What Limits Recursive Reasoning Models: Optimization, Architecture and Test-Time Scaling.* Systematic evaluation across algorithmic domains showing that optimization stability (gradient horizon, batch size, controlled state updates) often dominates architectural complexity. | **E2, E3, E6:** motivates controlled parameter-matched vs compute-matched comparisons and reporting negative results/limits honestly. |
| **Glass2026** | Torben Glass, Zhengxi Zhang, Paul Swoboda (2026) | Preprint · [arXiv:2611.23677](https://arxiv.org/abs/2611.23677) | *Simpler Tiny Recursive Models (STRM).* Simplifies nested recursive architectures to a single state and uniform update rule with multi-timescale EMA and slow readout channels. | Context for single-state recurrence vs two-state TRM. |

---

## 2. Deep dive — Research B focus (extrapolation, supervision and overthinking)

### 2.1 Why input reinjection and strict evaluation matter
- **Schwarzschild et al. (2021)** demonstrated that a recurrent ResNet with shared convolutional weights trained for $T_{\text{train}}$ steps on small mazes ($9\times 9$) can extrapolate to larger mazes by increasing $T_{\text{test}}$, whereas feedforward networks of fixed depth fail once path length exceeds their effective receptive field. However, performance frequently degrades when $T_{\text{test}}$ becomes much larger than $T_{\text{train}}$ (**overthinking**).
- **Bansal et al. (2022)** showed that two ingredients strongly reduce overthinking:
  1. **Recall / input reinjection:** concatenating the raw maze input $x$ to the hidden state $h_t$ at every iteration prevents latent state drift and anchors the computation to the walls, start and goal. Our `M1` and `M2` adopt this exact `[h, x]` reinjection design.
  2. **Depth-invariant / progressive supervision:** encouraging the recurrent block to move toward a fixed point rather than overfitting to an exact step count $T_{\text{train}}$.
- **Knutson et al. (2024)** warned that evaluating extrapolation only across grid size can be misleading: networks may learn fragile shortcuts (e.g., dead-end pruning or wall-following heuristics that break under shifted endpoint degrees or cycles), and high pixel-level accuracy or IoU does not imply a valid path. This directly motivates:
  - our **Wilson v2 symmetric fixed-size difficulty grid** `(L, E_min)` + **exact-matched contrasts** (`matched_comparisons.csv`),
  - our **strict no-repair path validator** (`src/evaluation/validator.py`), and
  - correlating `first_exact_success` with `L`, `half_L`, `E_bi`, `E_min`, and synchronous leaf-pruning depth `D` (`src/evaluation/sweep.py`).

### 2.2 Explicit distinction: exact TRM training vs our simplified M2 intermediate supervision
Per issue #10 and `docs/PROJECT_CONTEXT.md`, our final report must **never equate** our `M2` training objective with exact TRM training (Jolicoeur-Martineau, 2025):

| Dimension | TRM (Jolicoeur-Martineau, 2025) | Our M2 (simplified intermediate supervision) |
|---|---|---|
| **State representation** | Two coupled states: latent reasoning state $z$ and current solution state $y$, updated on a nested inner/outer schedule. | Single spatial latent state $h_t \in \mathbb{R}^{C \times H \times W}$ with linear readout $\hat{y}_t = g_\phi(h_t)$. |
| **Supervision & gradient policy** | Deep supervision across multiple refinement steps with gradient detachment between supervision cycles, EMA weights, and an adaptive halting head. | Full BPTT through all $T_{\text{train}} = 8$ shared steps; loss is the simple unweighted arithmetic mean $\frac{1}{T_{\text{train}}} \sum_{t=1}^{T_{\text{train}}} \mathcal{L}(\hat{y}_t, y)$, with no detachment, no EMA, and no halting head. |
| **Experimental purpose** | Maximize puzzle-solving accuracy across Sudoku, mazes, and ARC-AGI. | Isolate the **pure effect of intermediate vs final-only supervision** by holding architecture (`77,441` params), data, loss, optimizer, and full BPTT 100% identical between `M1` and `M2`. |

---

## 3. Draft structure for the Related Work section (final report, ~0.75–1 page)

1. **Learning iterative algorithms with weight-tied CNNs** (Schwarzschild et al., 2021; Bansal et al., 2022): test-time scaling on mazes, recall/input reinjection, and the overthinking phenomenon.
2. **Limits of maze extrapolation and strict evaluation** (Knutson et al., 2024): why size alone is insufficient, latent limit cycles, and the necessity of strict graph-validity checks without post-hoc repair.
3. **Tiny recursive reasoning models and optimization limits** (Wang et al., 2025 HRM; Jolicoeur-Martineau, 2025 TRM; Krishna et al., 2026; Shakhvalieva et al., 2026; Glass et al., 2026): positioning our controlled small-scale study of weight sharing (`M0-Params` / `M0-Compute` vs `M1`) and intermediate supervision (`M1` vs `M2`) on symmetric Wilson v2 difficulty contrasts.
