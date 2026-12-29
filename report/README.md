# When Do More Steps Help?

**Finding and Keeping Solutions in Recurrent Maze Solvers**
Mohamed Salh and Mohamed Chebli, CentraleSupélec, Deep Learning 2026–2027. Course report for [issue 12](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues/12).

## Build the paper

From the report directory run `tectonic main.tex` (tested with Tectonic 0.17). Alternatively use `latexmk -pdf main.tex` with a full TeX installation. The entry point for Overleaf is `main.tex`. All figures are included. No training, external data or Python packages are needed to compile the paper.

The [CVPR author kit](https://github.com/cvpr-org/author-kit) supplied the 2027 style, two-column layout and bibliography style. The paper uses its non-anonymous page-numbered option. Only the files included by `main.tex` enter the PDF.

## Figures

- [System](fig/system.tex) and [model comparison](fig/models.tex) are TikZ drawings, so they use the fonts of the paper. The system follows [the recurrent model](../src/models/recurrent.py) and [the M4 head](../src/models/quality.py).
- [figures.py](figures.py) draws the other figures and the small mazes `fig/example_*.pdf` of the system diagram. They show run 2, seed 42, OOD-L maze 62 (zero-based), as Figure 1 does. The script checks each step against the frozen outcomes and the scores printed in the diagram against the saved ones.
- The failure examples follow a fixed rule: the first maze with the median path length among those that no primary solver solves from step 8 to 16.

## Evidence

All paths below refer to the project repository. The experiment code is pinned at [3f70767](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/tree/3f707670a238b86b8ed2b5d3e9d4956680d07ad2). Use the report branch for the additional analysis scripts.

| Paper | Source |
| --- | --- |
| Sampling design and preliminary comparison | [Generator study](../reports/maze_difficulty/README.md), [Wilson v2 data and manifests](../docs/DATASET_PROTOCOL_V2.md), [audit](../reports/wilson_v2/README.md) |
| Initial, unpaired experiments | [Six Colab runs](../reports/research_b_colab_t4/README.md) |
| Controlled supervision and sharing | [Seed 42](../reports/wilson_v2_trio_42/README.md), [M3 pilot and full-size run](../reports/m3_pilot/README.md) |
| Longer horizon and scoring heads | [Run 2](../reports/phase2_m4/README.md), using horizon.csv, selection.csv, transfer.csv and the released run2/report_m4/cost.csv |
| Final accuracy, paired intervals and criteria | [Frozen YAML](../configs/final_evaluation.yaml), [counts and comparisons](../reports/final_2026-12-29/README.md), [digests](../reports/final_2026-12-29/results.json) |
| Hand-written path rule, added after the frozen evaluation | [path_rule.csv](../reports/final_2026-12-29/path_rule.csv), from `python -m report.path_rule` |
| Candidate availability, losses, ties and examples | `python -m report.check_results` and `python -m report.figures` from the repository root |

The original Wilson v2 evaluation splits are development data. The final set has already been used. These commands reproduce the frozen comparison in a clean checkout. Use a new random stream for any subsequent model choice.

## Reproduce from the repository root

Use Python 3.13 in a virtual environment. The generator recreates the data locally. GitHub access to the project is required to restore the weights. The ZIP containing additional head scores is optional.

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.study_maze_difficulty
python -m scripts.build_wilson_v2
python -m scripts.verify_wilson_v2
gh release download phase2-m4-2026-12-28 --pattern 'phase2-m4-weights.zip' --dir checkpoints
unzip -n checkpoints/phase2-m4-weights.zip -d checkpoints
```

Check the Wilson v2 content ID in `data/wilson_v2/dataset.json` against `bbf2723b4de8cd9579d19b9af9e2520b41b2f42614bb3e8a03071dac2857da8b`. The [release](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/releases/tag/phase2-m4-2026-12-28) restores `checkpoints/phase2_m4/`. The evaluator checks each selected weight file against the protocol SHA-256 entries.

```bash
sha256sum configs/final_evaluation.yaml
python -m scripts.final_evaluation build
python -m scripts.final_evaluation run
python -m scripts.final_evaluation report
git diff --exit-code -- reports/final_2026-12-29/{solved,differences}.csv
python -m report.check_results
python -m report.path_rule
python -m report.figures
```

The protocol digest is `8b4b9aabf956901b7ee314e9c8a82dccad93949287a5d2d57edcd55849c2831d`. The build and run commands refuse to replace existing final data or scores. If the archived mazes and outcomes are already in `checkpoints/final_2026-12-29/`, run just the last three Python commands. The check compares all 300 count rows and 156 interval rows with the CSV files, then prints the paired transitions and five missed solutions. The path rule has no parameter and reads no label. The figure script reconstructs three mask sequences with the saved solver and checks them against the archived outcomes. None of these scripts fits or selects a model.

The full-size M3 weights are in the course Drive archive and not in the release. With its `checkpoints` folder in `DIR`, `python -m report.m3_full --weights DIR` rebuilds [full_seed42.csv](../reports/m3_pilot/full_seed42.csv).

For fresh training runs see [the notebook guide](../notebooks/README.md). A seed does not uniquely identify the fitted GPU weights. Compare the archived checkpoints for exact replication. Keep checkpoints, raw outcomes and generated datasets outside Git.
