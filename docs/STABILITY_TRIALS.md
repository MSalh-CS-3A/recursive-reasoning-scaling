# M1/M2 stability trials

Status: proposal and tooling, to be agreed in #20. The trial results listed below are exploratory.

## Why

The main question of #20 is whether a recurrent CNN trained for 8 steps solves more mazes when it runs longer. With the block agreed in #20, it cannot:

- **The models collapse after 8 steps.** In the 1,000 / 200 pilots of PR #25, validation strict at the calibrated threshold goes from 0.681 at T = 8 to 0.006 at T = 16 for M1, and from 0.710 to 0.081 for M2. Both reach 0 at T = 64.
- **The state explodes.** The RMS of the hidden state grows by about 1.7× per step for M1 and 1.35× for M2, and the predictions spread onto walls.
- **The full runs show the same.** The Colab runs reported in PR #26 collapse in the same way on 10,000 mazes.

M0-Compute solves every validation maze whose path has 17 edges or fewer, which is its receptive field. All its errors are on longer paths. The held-out OOD splits have much longer paths (median 26 for OOD-L and 44 for 31×31), so this is where extra iterations could help.

## Variants

There are three update rules and two training objectives. Each combination is trained for M1 (final supervision) and for M2 (mean over the supervised steps), giving 12 configs in `configs/trials/`.

| Update (`model.update`, `model.state_norm`) | What changes | Parameters | MACs at T = 8 |
|---|---|---:|---:|
| `ref`: `residual`, `none` | the block of #20 | 77,441 | 136.22M |
| `rms`: `residual`, `rms` | the state is rescaled after every update to unit RMS over channels at each pixel, with a learned gain per channel. It uses no spatial statistics, so it behaves the same on every grid size. | 77,505 | 136.22M |
| `gru`: `gru`, `none` | a convolutional GRU with input reinjection: `z, r = σ(W [h, x])`, `h~ = tanh(W_h [r·h, x])`, `h' = (1 − z)·h + z·h~`. The state stays bounded at any number of steps. The width is C = 52, to stay within 2% of M1's budget. | 78,885 | 139.32M |

| Training (`training.progressive`) | What changes |
|---|---|
| standard | the loss of #20 at T_train = 8 |
| `_prog` | `(1 − α)·standard + α·progressive`, with α = 0.5. The progressive term follows Bansal et al. (2022): draw n in [0, 7] and k in [1, 8 − n], run n steps without gradient, detach the state, run k steps with gradient, and apply the loss to the last readout (M1) or to the mean over the k readouts (M2). The draws use their own generator, so the batch order and its hash do not change. |

M1 and M2 still differ only by the supervision. If a new block is selected, M0-Compute and M0-Params must receive it too before the main runs, and the parameter and MAC table of #20 must be recomputed.

## Selection, without the final test

The test splits of Wilson v2 were opened in PR #26 before the architecture was settled. From now on they serve as **development splits** for these trials. The final report needs **fresh test splits**: the same protocol and cells, a new seed namespace, and no topology repeated from v2.

Each trial is trained once (seed 42, 10,000 / 1,000 mazes, 50 epochs) and evaluated with the frozen-checkpoint sweep at T = 1, 2, 4, 8, 16, 32 and 64, at the threshold calibrated on validation:

1. **Stability:** validation strict at T = 64 is at least the value at T = 8 minus 0.01.
2. **Extrapolation:** on `test_ood_l` and `test_size_21`, strict solve rises with T, so the best budget is above 8 and T = 64 beats T = 8.
3. **Cost:** training time and latency per budget.

Report every variant, including the ones that fail.

## Commands

Train one variant, either locally or with `notebooks/colab_train.ipynb` and `CONFIG = "configs/trials/<variant>.yaml"`:

```
python -m scripts.train --config configs/trials/m1_gru_prog.yaml --output-dir checkpoints/trials/m1_gru_prog/42/01 --seed 42
```

Evaluate it and tabulate all trials:

```
python -m scripts.eval_sweep --checkpoint checkpoints/trials/m1_gru_prog/42/01/best.pt \
    --output-dir outputs/trials/m1_gru_prog --splits validation test_ood_l test_size_21
python -m scripts.summarize_trials --sweeps-dir outputs/trials --output outputs/trials/summary.md
```

On a T4, a full run takes about 3–4 minutes for the standard objective. The progressive objective adds up to eight extra steps per batch.

## Results

### CPU pilots of the M1 variants (exploratory)

Settings: seed 42, balanced 1,000 train / 200 validation mazes, 50 epochs, CPU with 6 threads, code of `3746d91`. Each checkpoint was evaluated with the sweep on all 1,000 validation mazes and on `test_ood_l`, at its calibrated threshold.

| Variant | Training time | Val T = 8 | Val T = 16 | Val T = 64 | OOD-L T = 8 | OOD-L best (T) |
|---|---:|---:|---:|---:|---:|---:|
| `m1_ref` | 209 s | 0.666 | 0.015 | 0.000 | 0.059 | 0.059 (8) |
| `m1_rms` | 246 s | 0.743 | 0.098 | 0.000 | 0.080 | 0.080 (8) |
| `m1_gru` | 308 s | 0.115 | 0.105 | 0.010 | 0.001 | 0.004 (16) |
| `m1_ref_prog` | 454 s | 0.695 | 0.176 | 0.000 | 0.034 | 0.034 (8) |
| `m1_rms_prog` | 400 s | 0.779 | 0.099 | 0.000 | 0.083 | 0.083 (8) |
| `m1_gru_prog` | 530 s | 0.219 | 0.196 | 0.035 | 0.000 | 0.003 (16) |

- **No variant passes the stability criterion.** Every one loses most of its solved mazes by T = 16.
- **Bounding the state stops the explosion but not the collapse.** With `rms` or `gru`, the readout is still correct only near the training budget.
- **RMS normalization helps at T = 8:** `+0.08` on validation, and `+0.11` with the progressive loss.
- **The progressive loss with T_train = 8 helps only a little at T = 16:** 0.176 against 0.015 for `ref`.
- **The GRU learns slowly at this data size but degrades the least:** 0.035 at T = 64 with the progressive loss. It must be judged on 10,000 mazes.
- **These pilots use a tenth of the data.** The full T4 runs decide.

### Candidates for a second round (not implemented)

In every variant above, the model never runs more than 8 steps during training. The progressive loss only redraws the step count within those 8 steps. Bansal et al. trained their maze models with many more iterations than the paths need. Two candidates follow:

- **A longer training horizon:** the progressive loss, or a random T, up to 16–32 steps, with the inference budgets unchanged. Training compute then differs from M0-Compute, which the report must state.
- **A hold term:** after the supervised steps, run up to 8 more steps and require the readout to stay correct.

Full runs on T4: pending.

