# Running experiments from notebooks

Open [cpu_smoke.ipynb](cpu_smoke.ipynb) in Jupyter or VS Code and run all cells in order in a fresh kernel. These tools start the kernel in `notebooks/`, so the first cell moves to the repository root and puts it on the import path. In Colab, extract the [source archive](../CONTRIBUTING.md#automated-checks-and-delivery), set `ROOT` in the first cell to the extracted folder, for example `Path("/content/maze")`, and install the requirements with `!pip install -r requirements.txt` in a temporary cell that you do not commit. The smoke example calls the same synthetic timing routine as `python -m scripts.benchmark_env` with a smaller profile. It runs on CPU without downloading the maze dataset.

A run notebook has three jobs.

1. Locate the repository root with the example's first cell, import the entry point from `src/` and choose a committed config or a few explicit overrides.
2. Call the entry point. Pass the device, seed and output path through the run configuration when applicable.
3. Display the returned metrics or figures. Record the config, commit and dataset ID alongside the run outside Git.

Implement models in `src/models/` and training in `src/training/`. Put data preparation and metrics in their corresponding modules. When adding a training run, expose a callable in `src/training/` and test it on CPU before importing it into a notebook. Use the [output contract](../docs/MODEL_INTERFACE.md) for each predictor.

The architecture definition lives in `src/models/`. To resume a run, pass its checkpoint path to the imported training function. Keep weights under `checkpoints/<run_id>/` or on persistent external storage. Avoid embedding tensors or checkpoint bytes in the notebook.

Keep committed code cells valid Python. Move definitions, loops, comprehensions, PyTorch operations and optimizer calls into `src/`. Keep package installation, shell commands and credentials out of committed notebooks. Clear outputs and execution counts before committing. Run `python -m pytest -q tests/test_notebooks.py` from the root to check the cells and run the smoke notebook.
