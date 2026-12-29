# Running experiments from notebooks

Open [cpu_smoke.ipynb](cpu_smoke.ipynb) in Jupyter or VS Code and run all cells in order in a fresh kernel. These tools start the kernel in `notebooks/`, so the first cell moves to the repository root and puts it on the import path. In Colab, extract the [source archive](../CONTRIBUTING.md#automated-checks-and-delivery), set `ROOT` in the first cell to the extracted folder, for example `Path("/content/maze")`, and install the requirements with `!pip install -r requirements.txt` in a temporary cell that you do not commit. The smoke example calls the same synthetic timing routine as `python -m scripts.benchmark_env` with a smaller profile. It runs on CPU without downloading the maze dataset.

## Training on Colab

[colab_train.ipynb](colab_train.ipynb) trains one run of the issue #20 plan, identified as `phase/model/seed/attempt`. On Colab it mounts Google Drive, extracts `maze.tar.gz` from `MyDrive/recursive-reasoning-scaling/` and reads the frozen dataset from `data/wilson_v2/` there. Runs are written to `checkpoints/<run ID>/` in that folder. Locally it uses the repository root instead. The notebook's first cell lists the setup steps.

Before training, the notebook prints the commit, the device and the dataset ID, and stops if the dataset is not the frozen Wilson v2. It then calls `run_training_from_config` with `on_epoch_end=LiveProgress(...)`. After each epoch, `LiveProgress` redraws the loss and validation curves in place and prints a line with the best epoch and the estimated time left. The trainer also rewrites `history.json` and `status.json`, and `LiveProgress` saves `progress.png`. After a disconnection, run all cells again with the same parameters to resume from `last.ckpt`. The trainer refuses to resume when the commit, the dataset or a setting other than `max_epochs`, the device or the data location has changed; start a new attempt instead. Each run records the hash of its initial weights and of every epoch's batch order, so paired runs can be checked against the issue #20 register. To read the saved state without training, call `show_run(RUN_DIR)`. The last cells print a results table and a row for the run register.

A run notebook has three jobs.

1. Locate the repository root with the example's first cell, import the entry point from `src/` and choose a committed config or a few explicit overrides.
2. Call the entry point. Pass the device, seed and output path through the run configuration when applicable.
3. Display the returned metrics or figures. Record the config, commit and dataset ID alongside the run outside Git.

Implement models in `src/models/` and training in `src/training/`. Put data preparation and metrics in their corresponding modules. When adding a training run, expose a callable in `src/training/` and test it on CPU before importing it into a notebook. Use the [output contract](../docs/MODEL_INTERFACE.md) for each predictor.

The architecture definition lives in `src/models/`. To resume a run, pass its checkpoint path to the imported training function. Keep weights under `checkpoints/<run_id>/` or on persistent external storage. Avoid embedding tensors or checkpoint bytes in the notebook.

Keep committed code cells valid Python. Move definitions, loops, comprehensions, PyTorch operations and optimizer calls into `src/`. Keep package installation, shell commands and credentials out of committed notebooks. Clear outputs and execution counts before committing. Run `python -m pytest -q tests/test_notebooks.py` from the root to check the cells and run the smoke notebook.

## M0 block supervision experiment

[M0_DS_Wilson_v2.ipynb](M0_DS_Wilson_v2.ipynb) runs an exploratory comparison from issue #20. The local default is a CPU-sized smoke check. Colab defaults to the full paired M0-DS and M0-Compute runs with seed 42. Set `GROUP` to `"solo"` for M0-DS alone or `"trio"` to add M2. Use a fresh kernel. Keep the same profile, seed and attempt to resume.

Use the same Drive project folder and frozen dataset as above. For this experiment generate a separate source archive from the commit containing the notebook and its modules. Run the following command at the repository root and upload the resulting file to `MyDrive/recursive-reasoning-scaling/`.

```bash
git archive --format=tar.gz --prefix=maze/ -o ../maze-m0ds.tar.gz HEAD README.md AGENTS.md CONTRIBUTING.md requirements*.txt docs src scripts tests notebooks configs papers/README.md
```

The launcher calls `src.training.m0_comparison` and exports a ZIP under `checkpoints/m0-comparison/`. Keep the weights and resume state in their original run directories. Treat Wilson v2 scores as development measurements.

## M3 answer memory experiment

[M3_memory.ipynb](M3_memory.ipynb) compares a learned write gate with direct replacement.
Build the archive from the working branch with the command below and put it in
`MyDrive/recursive-reasoning-scaling/` beside the existing `data/wilson_v2/` directory.

```bash
git archive --format=tar.gz --prefix=maze/ -o ../maze-m3.tar.gz HEAD README.md AGENTS.md CONTRIBUTING.md requirements*.txt docs src scripts tests notebooks configs papers/README.md
```

In a fresh Colab T4 runtime, run all cells. The default CONFIGS list trains both
full-width models with seed 42. The notebook automatically reuses the previous
`checkpoints/m0-comparison/full/m2/42/01/best.pt` if present and checks the pairing
against its metadata. Its original evaluation stays in `dev/`. New evaluations go
into `dev_memory/`. When the reference is absent, append `"configs/exp_m2.yaml"` to
CONFIGS to train it too. Set M2_REFERENCE to None for a standalone comparison.

Locally, the default is a one-epoch smoke run. To repeat the CPU pilot, set
SMOKE=False and M2_REFERENCE=None, and select `configs/pilot_m3.yaml`,
`configs/pilot_m3_ungated.yaml` and `configs/pilot_memory_m2.yaml`. Keep the same
attempt to resume interrupted runs. Use a new attempt after changing settings or revision.
The ZIP contains scores.csv for raw predictions, readouts.csv for both selection
rules, a Markdown summary, run metadata, histories and per-example raw scores.
See the [pilot report](../reports/m3_pilot/README.md) for definitions and limitations.

## Experiments A and B on Colab or Kaggle

[phase2_horizon.ipynb](phase2_horizon.ipynb) (A) continues the trained M2 and ungated M3 for
50 epochs, with and without a detached prefix of up to 24 steps
([module](../src/training/horizon.py)). [m4_quality_head.ipynb](m4_quality_head.ipynb) (B)
freezes a solver and trains small heads that recognize an exact answer
([module](../src/training/quality.py)). B runs on the phase 1 solver alone. When runs from A
are present, it also trains heads for them.

Both use one package, `maze-m4.zip`, with three folders side by side: `maze/` (this source
tree), `wilson_v2/` (the frozen data) and `phase1/<model>/<seed>/best.pt`. A seed without a
phase 1 checkpoint is trained from its `configs/exp_*.yaml` file in A.

- Colab: put the ZIP in `MyDrive/recursive-reasoning-scaling/`, choose a T4 and run all
  cells. Runs and results persist in the `m4/` folder there. Finished runs are reused.
- Kaggle: attach a private dataset made from the ZIP, choose GPU T4 x2 and use Save & Run
  All. Results are in `/kaggle/working/`. To use runs from A in B, attach A's output.
  A saved version keeps its files: `kaggle kernels output <owner>/<notebook> -p <folder>`
  downloads them, and `--file-pattern 'heads\.pt$'` with `--page-size 200` selects the small ones.
  If the background run stays queued, open the notebook and use Run All instead. **Files of an
  interactive session are deleted when it stops.** Download `phase2-results.zip` and
  `m4-results.zip` as soon as each appears, and check them before stopping the session.

Elsewhere both notebooks run a CPU smoke check and write to `outputs/`. Run A before B, since
the smoke solver comes from A. Results for M2 on three seeds, and the location of the trained
weights, are in the [report](../reports/phase2_m4/README.md).
