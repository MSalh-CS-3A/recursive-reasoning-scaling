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

## Before editing

- Check `git status -sb` and the target branch. Preserve unrelated edits. Read the issue, its latest discussion and the relevant tests. Use the merged code and decision log to distinguish adopted interfaces from proposals.
- Follow [CONTRIBUTING.md](CONTRIBUTING.md) for the directory layout and acceptance checks. Keep code, examples, tests and documentation in sync. Explain any change to a scientific comparison in the PR.
- For data work read [Wilson v2](docs/DATASET_PROTOCOL_V2.md). For metrics or losses read [loss and evaluation](docs/LOSS_AND_EVALUATION.md) and check its status. Team ownership and experiment selection are tracked separately in #14 and #20.

## Source and notebook boundaries

- Implement predictors and shared layers in `src/models/`, objectives and optimization in `src/training/`, data access in `src/data/`, metrics and validation in `src/evaluation/`. Keep dependencies flowing from launchers to `src/`. Keep `scripts/` focused on command-line entry points, generation and reporting.
- Keep architecture source (Python classes and reusable layers) in `src/models/`. Store learned parameters, optimizer state and resumable snapshots under `checkpoints/<run_id>/` by default or in configured external storage. Keep weights out of Git and source archives. A notebook imports the runner and passes a checkpoint path.
- Use notebooks only to import, configure, launch and display. Follow [the notebook example](notebooks/cpu_smoke.ipynb). Move model construction, epoch loops, checkpoint logic, metric computation and plots into importable functions. Clear execution counts and outputs. Start with the example's root cell and run all cells from a fresh kernel.
- Honor the [merged model contract](docs/MODEL_INTERFACE.md). A batch contains `(x, y, metadata)`. Feed only `x` to the predictor. Return raw logits. Evaluate M0 once and use `select_iterations` on recurrent sequences. Classify with `check_model_contract` at two or more steps.
- Use one-based iteration labels. The following reporting rules come from the [loss and evaluation proposal](docs/LOSS_AND_EVALUATION.md) and become binding once the team adopts it: report first observed success for sparse sweeps and exact first success only when every step is evaluated, measure latency separately at each budget and count how often solved mazes become unsolved at later steps.

## Before handing off

1. Add or update tests for the changed behavior, including invalid inputs and a small CPU example. Use fixtures or temporary directories for generated data. Check gradients and sharing for new recurrent predictors.
2. Run `python -m ruff check .`, `OMP_NUM_THREADS=1 python -m pytest -q` and `git diff --check`. Inspect the staged file list for credentials, notebook output and generated data.
3. Include commands and measured results in the PR. Distinguish local checks from hosted CI and report any checks still pending. Let the other contributor review before merging.
