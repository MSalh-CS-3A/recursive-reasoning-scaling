# Research B — Colab Tesla T4 Full Experiment Results (Issues #6, #7, #8, #9)

Measured results from Mohamed Chebli's assigned half of the issue #20 training matrix executed on **Google Colab Tesla T4** (`feat/issue-7-scaling-sweep`, commit `53780af`, frozen Wilson v2 dataset `bbf2723b4de8...`, 10,000 train / 1,000 val, 50 epochs, AdamW `lr=1e-3`, `wd=1e-2`, batch 64, base loss `0.8 L_free + 0.2 L_wall`).

> **Status: exploratory.** These runs used commit `53780af`, before #23, #25 and #27 were merged. They have no run-identity hashes and use the earlier batch order. Each model has 1 or 2 seeds, and the M1/M2 runs of one seed are not paired. The test splits were evaluated before the four configurations were frozen together, as #20 planned. Since the M1/M2 architecture is now being revised, these splits serve as development splits for the stability trials (`docs/STABILITY_TRIALS.md`), and the final report needs fresh test splits. Read the numbers below as observations, not as results.
>
> **Scope note:** This report covers Chebli's 6 completed full runs (`M0-Params` seeds 42 & 456, `M0-Compute` seed 123, `M1` seeds 123 & 456, `M2` seed 42). Combining these sweep JSONs with Mohamed Salh's complementary 6 runs (`M0-Compute` 42/456, `M1` 42, `M2` 123/456, `M0-Params` 123) via `python -m scripts.make_figures` will yield the complete 3-seed means for every model.

## 1. Validation selection & training cost (Colab Tesla T4)

| Run | Params | MACs (15x15, T=8) | Train time | Best epoch | Calibrated $\tau$ | Val strict @0.5 | Val strict @$\tau$ | Val IoU @$\tau$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m0_params` (seed 42) | 75,439 | 16.89M | 117.6 s | 29 | 0.8 | 94.6% | 95.4% | 0.9944 |
| `m0_params` (seed 456) | 75,439 | 16.89M | 118.2 s | 35 | 0.5 | 96.4% | 96.4% | 0.9958 |
| `m0_compute` (seed 123) | 606,529 | 136.22M | 178.7 s | 34 | 0.5 | 99.6% | 99.6% | 0.9996 |
| `m1` (seed 123) | 77,441 | 136.22M | 182.8 s | 43 | 0.9 | 98.8% | 99.1% | 0.9989 |
| `m1` (seed 456) | 77,441 | 136.22M | 182.6 s | 38 | 0.6 | 99.2% | 99.3% | 0.9991 |
| `m2` (seed 42) | 77,441 | 136.22M | 246.1 s | 35 | 0.5 | 98.8% | 98.8% | 0.9991 |

## 2. Strict solve rate on the current test splits at $T = 8$ (calibrated $\tau$; exploratory)

| Model | Params | Seeds | Latency (15x15, T=8) | ID (2,000) | OOD-E (1,000) | OOD-L (1,000) | OOD-LE (500) | Size 21 (1,000) | Size 31 (1,000) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0-Params` | 75,439 | 2 | 0.055 ms/ex | 96.2 ± 1.3% | 95.6 ± 1.5% | 23.1 ± 7.6% | 15.1 ± 3.8% | 40.9 ± 1.3% | 20.2 ± 1.4% |
| `M0-Compute` | 606,529 | 1 | 0.082 ms/ex | 99.0% | 99.2% | 39.0% | 21.0% | 43.5% | 23.1% |
| `M1` (final) | 77,441 | 2 | 0.084 ms/ex | 99.1 ± 0.1% | 99.1 ± 0.1% | 29.6 ± 7.3% | 19.4 ± 6.2% | 44.5 ± 2.3% | 23.1 ± 0.5% |
| **`M2` (mean)** | **77,441** | 1 | **0.083 ms/ex** | **99.1%** | 97.2% | **59.1%** | **42.4%** | **47.9%** | **24.4%** |

![Strict solve rate vs inference iterations](scaling_curves.png)

## 3. Inference scaling ($T = 1 \dots 64$) and overthinking ($T_{\text{train}} = 8 \to T$)

| Model | Split | T=4 | T=8 | T=16 | T=32 | T=64 | Overthinking 8→16 | Overthinking 8→32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `M1` | `test_id` | 16.6% | 99.1% | 6.7% | 0.3% | 0.1% | 93.3% | 99.7% |
| `M2` | `test_id` | 52.5% | 99.1% | 66.0% | 2.5% | 0.0% | **33.9%** | 97.4% |
| `M1` | `test_ood_l` | 0.0% | 29.6% | 3.9% | 0.0% | 0.0% | 98.3% | 100.0% |
| `M2` | `test_ood_l` | 5.4% | **59.1%** | 36.2% | 0.1% | 0.0% | **55.8%** | 100.0% |
| `M1` | `test_ood_le` | 0.0% | 19.4% | 3.8% | 0.0% | 0.0% | 97.8% | 100.0% |
| `M2` | `test_ood_le` | 5.6% | **42.4%** | 29.2% | 0.4% | 0.0% | **54.7%** | 99.5% |
| `M1` | `test_size_21` | 7.3% | 44.5% | 2.4% | 0.2% | 0.0% | 95.9% | 99.4% |
| `M2` | `test_size_21` | 16.6% | **47.9%** | 34.5% | 1.2% | 0.0% | **35.7%** | 97.5% |

![Overthinking comparison M1 vs M2](overthinking_comparison.png)

![Compute vs accuracy frontier on OOD-LE](compute_frontier_test_ood_le.png)

## 4. Observations (exploratory, 1–2 seeds per model)

1. **Consistent with H2, to be confirmed with 3 paired seeds:** Holding architecture (`77,441` params), compute (`136.22M` MACs), data, loss, and full BPTT identical, intermediate supervision (`M2`) doubles OOD-L (`59.1%` vs `29.6%`) and OOD-LE (`42.4%` vs `19.4%`) strict solve rates at $T=8$, and solves `52.5%` of ID mazes already by $T=4$ (vs `16.6%` for `M1`). This rests on one M2 seed, while M1's OOD-L rate differs by ±7.3 points between its two seeds.
2. **H1 may depend on the budget axis (same caveat):** At matched parameters (`75k` vs `77k`), both recurrent models beat `M0-Params` everywhere. At matched compute (`136.22M` MACs, `~0.083 ms/sample` on T4), weight tying alone (`M1`) falls short of `M0-Compute` on OOD-L/OOD-LE (`29.6%` vs `39.0%`), whereas weight tying **plus intermediate supervision (`M2`)** substantially surpasses `M0-Compute` (`59.1%` vs `39.0%` OOD-L; `42.4%` vs `21.0%` OOD-LE) with **7.8× fewer parameters**.
3. **No gain beyond $T_{\text{train}}$ (H3 not supported) and strong overthinking (H4):** Neither `M1` nor `M2` improves overall solve rate beyond $T_{\text{train}}=8$; both collapse near `0%` by $T=32, 64$. However, `M2` cuts $T=8 \to 16$ overthinking roughly in third on ID (`33.9%` vs `93.3%`) and nearly in half on OOD-LE (`54.7%` vs `97.8%`), maintaining `0.964` ID IoU and `0.746` OOD-LE IoU at $T=16$.
4. **Length $L$ dominates branching $E_{\min}$:** All models achieve `95.6%–99.2%` strict solve on `test_ood_e` (high $E_{\min}$, short/medium $L$), suggesting that path length ($L$), rather than off-path exploration ($E_{\min}$), limits generalization at $T_{\text{train}}=8$. This agrees with M0-Compute on validation, where every error is on a path longer than its 17-pixel receptive field.

Files: [summary_tables.md](summary_tables.md), [multi_seed_summary.json](multi_seed_summary.json).
