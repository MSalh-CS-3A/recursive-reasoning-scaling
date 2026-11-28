# Compute plan: CPU-first, optional Colab T4

Hardware is uncertain. Local CPUs are available as a fallback; a T4 may be allocated by Google Colab, but neither a GPU nor uninterrupted sessions are guaranteed. Do not assume L4, multiple GPUs, or specific wall-clock capacity.

| Profile | Suggested initial settings | Purpose |
|---|---|---|
| Smoke (CPU) | 32 examples, width 16, batch 4–8, 2–4 iterations | Overfit/debug, verify correctness |
| CPU pilot | 1000 train examples, width 16–32, batch 8–16, 8 iterations | Initial scientific result if feasible |
| T4 pilot | 1000 train examples, width 32–64, batch 16–64, 8 iterations | Benchmark and initial comparisons |
| Main | Scale only after measured pilot | M0/M1/M2 ID/OOD and inference sweep |

Settings are proposals, not measured limits. Implement device auto/cpu/cuda, deterministic seed handling and resumable training. Use CPU for dataset generation and tests. Time a short run (record forward/backward time and throughput), estimate total run cost, then decide model width and budget. Keep CPU and GPU latency comparisons separate. If using Colab, clone repo, install dependencies, preserve manifests/checkpoints and logs outside ephemeral runtime (e.g. Drive), then resume. Never store secrets in repo.

If GPU access fails, prioritize fixed-size ID/OOD and the supervision comparison; optional extensions can be dropped. Report budget and any deviations explicitly.
