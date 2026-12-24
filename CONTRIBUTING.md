# Development and review

Work from the repository root. See [setup](README.md#run-locally) for the environment and [AGENTS.md](AGENTS.md) for the project constraints. Keep each change on a short-lived branch from `main`. Link the relevant issue and ask the other contributor to review the PR.

## Where to implement a change

| Location | Responsibility |
| --- | --- |
| `src/data/` | Generation primitives, identities, sample loading and conversion to tensors |
| `src/models/` | PyTorch modules, shared blocks, readout and the [forward contract](docs/MODEL_INTERFACE.md) |
| `src/training/` | Losses, optimizer steps, supervision, device choice, seeds, checkpointing and run orchestration |
| `src/evaluation/` | Strict path validation, thresholding, metrics and iteration comparisons |
| `configs/` | Versioned parameters and small CPU profiles |
| `scripts/` | Command-line arguments, calling library code and writing reports |
| `notebooks/` | [Run launchers](notebooks/README.md) that import from `src/`, set parameters and show results |
| `tests/` | Small deterministic fixtures, regression tests and CPU integration checks |

Keep imports side-effect free. Loading a module must be possible without a GPU, the full dataset, a network connection or a running notebook. Run commands as `python -m scripts.<module>` from the repository root. Keep paths configurable. `src/training/benchmark.py` estimates compute costs by timing synthetic optimizer steps of `BenchmarkRecurrentCNN`. Its timing results cannot establish maze-solving accuracy.

## Architecture source and saved weights

Commit the Python definition of a network to `src/models/`. For instance, the benchmark imports `BenchmarkRecurrentCNN`, which follows the [model contract](docs/MODEL_INTERFACE.md), from `src.models.benchmark`. The training code owns serialization and reconstruction.

Use a separate directory per run, such as `checkpoints/m1-seed42/best.pt` for the selected weights and `checkpoints/m1-seed42/last.ckpt` for resume state. The resume checkpoint should include model state, optimizer, schedule and random generator state where applicable. Store the matching config, data ID and Git SHA with the run. Pass storage locations explicitly so Colab can use persistent storage. In a notebook, import the runner and pass the checkpoint path as a parameter.

Git ignores the checkpoint and weight directories. CI checks tracked paths for common model file formats, even when force-added. Review the staged file list for any additional generated files before committing.

## Python and PyTorch

- Use descriptive names, type public interfaces and document tensor axes, units, defaults and exceptions. Keep a single implementation of each scientific rule. Prefer a plain function when no state is needed.
- Keep device placement explicit. Create temporary tensors on the input device, support CPU and use evaluation mode with gradients disabled for inference. Keep logits raw through the loss and use the shared evaluator for thresholding.
- A model owns its forward computation. The trainer owns supervision, gradient policy and optimizer updates. An iteration, an optimizer step and an epoch are different units. Use separate fields for each.
- Start with a regression test for the observed failure. Use generated examples and temporary paths. Keep test inputs small and fix the seed where randomness matters. Assert behavior and values rather than a timing target.
- Preserve public calls or migrate all callers, examples and tests together. Keep English docstrings and repository documentation. Record scientific deviations and their rationale in [DECISIONS.md](docs/DECISIONS.md).

## Evidence by change

| Change | Evidence to include in the PR |
| --- | --- |
| Maze predictor | Run `check_model_contract` with at least two steps. Check 15, 21 and 31 grids, the one-step path, finite logits, and gradient flow. For recurrent predictors verify parameter sharing and agreement across iteration budgets. |
| Loss or training | Check a small hand-computable case, finite gradients, a CPU optimizer update and resume behavior where applicable. When comparing M1/M2 hold the architecture, data and gradient policy fixed. |
| Dataset | Verify deterministic generation, split isolation, labels, shape, dtype and manifest identity. Use temporary data. |
| Evaluation | Include exact solutions and invalid masks, threshold ties and iteration labels. Show counts for any ratio with a possibly empty denominator. |
| Notebook or CLI | Run a small example from a fresh process. Confirm the same imported function works from Python. Clear notebook outputs before committing. |

Tune on validation. Preserve the Wilson v2 manifests and the order of reported iteration budgets. Record the Git SHA, data ID, resolved config, seed, device, versions, optimizer step count and measured time for experiments. Keep raw runs, credentials, checkpoints and datasets outside Git. See [compute](docs/COMPUTE.md) before launching training.

## Automated checks and delivery

Pull requests and pushes to `main` run [CPU checks](.github/workflows/ci.yml) with Python 3.13. Run these checks locally before review.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m ruff check .
OMP_NUM_THREADS=1 python -m pytest -q
git diff --check
```

Ruff checks Python and notebook cells for errors. Pytest checks the scientific code, inspects notebook source and runs the synthetic CPU smoke notebook from `notebooks/`, where Jupyter starts the kernel. It starts no training. Static checks catch common misplaced definitions and optimizer calls. Reviewers also check for duplicated logic and verify that the imported run function reproduces the notebook from a fresh kernel.

Each run retains its pytest XML report for seven days when available. CI extracts the source archive and runs the test suite inside it. After a successful push to `main`, GitHub Actions delivers that archive as `maze-<commit SHA>` for 14 days. Downloading an artifact requires a GitHub login: use the workflow run page or `gh run download <run-id> --name maze-<commit SHA>`. Unzip the download and extract `maze.tar.gz`. Start from the extracted `maze/` directory with the dependencies installed. Git embeds the commit SHA in `src/revision.py` when creating the archive. Compare it with the artifact name before a run. Supply the frozen dataset separately for experiments. The archive contains source, tests, docs, configs and launchers. GPU allocation and experiment launches stay manual.
