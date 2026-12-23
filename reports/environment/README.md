# Environment & Compute Benchmark (Issue #1)

Reproducible hardware/software verification and micro-benchmark for representative weight-shared recurrent CNN training steps (`15x15` raster, `BCEWithLogitsLoss`, `AdamW`, forward + backward + optimizer step).

## How to reproduce

From the repository root:

```bash
python -m scripts.benchmark_env --device auto --output reports/environment/<machine_name>.json
```

To run the same benchmark on Google Colab (with a T4/L4 GPU runtime):

```bash
python -m scripts.benchmark_env --device cuda --output reports/environment/colab_t4.json
```

## Measured results

### 1. Google Colab GPU — Tesla T4 (`colab_t4.json`)

- **OS / CPU:** Linux (`x86_64`), 2 CPU cores (`torch.get_num_threads() = 1`)
- **GPU:** `Tesla T4` (14,912.7 MB VRAM, compute capability `7.5`)
- **Versions:** Python `3.13.18`, PyTorch `2.14.1+cu130` (CUDA `13.0`), NumPy `2.4.6`

| Profile | Params | Batch | Iter | Step (ms) | Samples/s | Peak VRAM (MB) | Est. Smoke (32, 50ep) | Est. Pilot (1k, 50ep) | Est. Full (10k, 50ep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke_w16_b8_t4` | 5,537 | 8 | 4 | 3.42 | 2,341.1 | 1.85 | 0.01 min | 0.36 min | 3.56 min |
| `pilot_w16_b16_t8` | 5,537 | 16 | 8 | 5.78 | 2,769.3 | 6.42 | 0.01 min | 0.30 min | 3.01 min |
| `pilot_w32_b16_t8` | 20,289 | 16 | 8 | 8.41 | 1,901.8 | 21.92 | 0.01 min | 0.44 min | 4.38 min |
| `pilot_w64_b64_t8` | 77,441 | 64 | 8 | 19.35 | 3,307.4 | 116.11 | 0.02 min | 0.26 min | 2.53 min |

### 2. Local CPU — Mohamed Chebli (`local_cpu_chebli.json`)

- **OS / CPU:** Windows 11, AMD64, 12 logical cores (`torch.get_num_threads() = 6`)
- **GPU:** None (`CUDA available: False`)
- **Versions:** Python `3.13.15`, PyTorch `2.15.0+cpu`, NumPy `2.5.3`
- **Test suite:** `python -m pytest -q` → 67 passed in 43.46s

| Profile | Params | Batch | Iter | Step (ms) | Samples/s | Est. Smoke (32, 50ep) | Est. Pilot (1k, 50ep) | Est. Full (10k, 50ep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke_w16_b8_t4` | 5,537 | 8 | 4 | 15.7 | 509.2 | 0.05 min | 1.64 min | 16.4 min |
| `pilot_w16_b16_t8` | 5,537 | 16 | 8 | 37.7 | 424.4 | 0.06 min | 1.98 min | 19.6 min |
| `pilot_w32_b16_t8` | 20,289 | 16 | 8 | 68.2 | 234.5 | 0.11 min | 3.58 min | 35.5 min |
| `pilot_w64_b64_t8` | 77,441 | 64 | 8 | 491.2 | 130.3 | 0.41 min | 6.55 min | 64.3 min |

*Note: Runtime estimates cover training steps only (excluding validation passes and DataLoader overhead).*

## Takeaways for compute allocation

- **25.4× speedup on Colab T4** for the target `pilot_w64_b64_t8` profile (`19.35 ms` vs `491.2 ms` per step), using only **116 MB** of the 15 GB VRAM.
- **Full 10,000-sample training** at `hidden_channels=64, batch_size=64, T_train=8, 50 epochs` takes only **~2.5 min per run** on Colab T4, making multi-seed (42/123/456) M0/M1/M2 experiments and inference sweeps (up to $T_{\text{test}}=64$ and $31\times 31$ grids) easily feasible within the project timeline.
- **Local CPU** remains ideal for fast unit tests, smoke tests (< 30 s) and pilot debugging (2–7 min).
- Keep all final training and wall-clock latency comparisons on **Colab Tesla T4** for hardware consistency.
