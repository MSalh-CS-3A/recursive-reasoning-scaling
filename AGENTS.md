# Coding agent instructions

Read README.md, docs/PROJECT_CONTEXT.md, docs/EXPERIMENTS.md and docs/ROADMAP.md before making changes. Consult papers/README.md for research background. Work on one GitHub issue at a time; keep PRs small and reviewable. Do not silently change the protocol or claim results from unexecuted experiments. The team must understand and review all implementation.

- Python + PyTorch; prefer simple modular code, typed interfaces, deterministic generation and pytest.
- Start with CPU smoke tests, then benchmark local CPU and Google Colab T4 if allocated (not guaranteed). Do not launch expensive runs without checking budget.
- Keep train/validation/test independent, freeze dataset manifests, tune on validation only, log seeds/config/commit/device and actual compute. Never use BFS to repair neural predictions before primary evaluation.
- Separate model forward iterations from optimizer updates and epochs. M1 and M2 must share architecture and gradient truncation policy; only supervision differs.
- Store datasets, checkpoints, raw experiment outputs outside Git. Keep small summaries, plots and configs tracked. Never commit credentials or third-party PDFs without checking redistribution rights.
- Use tests for generator, BFS, path validation, tensor shapes, weight sharing, losses and inference sweep. Report tests actually run.
- First priority: generate data and validate metrics, then train baseline. Do not start full HRM/TRM reproduction before core experiments.
- Document decisions and deviations in docs/DECISIONS.md. English repository documentation; final report may be French.

Read docs/COMPUTE.md before planning runs. All core commands must support CPU; GPU must remain optional. Use configurable device, small smoke/pilot settings, and resumable checkpoints. Do not rely on an always-on Colab session.

Read docs/COLLABORATION.md before choosing an issue. Foundation ownership is temporary; both students must contribute to modeling and scientific experiments. Research A and B share one architecture/training API and frozen data. Coordinate ownership in issue #14; do not assign people or change their agreed roles without team approval.
