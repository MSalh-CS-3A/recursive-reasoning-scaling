# Recursive Reasoning Scaling

CentraleSupélec — Deep Learning, 2026–2027. Research project by Mohamed Salh and Mohamed Chebli.

**Question:** Can a small neural network with shared weights improve maze-solving predictions by performing more iterations at inference, particularly on harder instances than those seen during training?

This is a controlled small-scale experimental study inspired by recurrent algorithm learning, HRM and TRM, not a claim of a novel architecture or a full reproduction of those papers.

## Run locally

Start at the repository root with Python 3.13 and a virtual environment.

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
OMP_NUM_THREADS=1 python -m pytest -q
python -m scripts.benchmark_env --device cpu --warmup 1 --repeats 2
```

For a small synthetic timing run, open [the CPU notebook](notebooks/cpu_smoke.ipynb) in Jupyter or VS Code and run all cells. Its first cell finds the repository root. Keep models, training and evaluation in `src/`. Each notebook imports those functions, supplies configuration and displays results.

- [Model inputs, logits and iteration indexing](docs/MODEL_INTERFACE.md)
- [Coding rules, tests and continuous delivery](CONTRIBUTING.md)
- [Notebook workflow](notebooks/README.md)

## Start here
- [AGENTS.md](AGENTS.md): instructions for Codex and other coding agents.
- [Project context](docs/PROJECT_CONTEXT.md): declared scope, constraints and design decisions.
- [Experimental protocol](docs/EXPERIMENTS.md): data, models, metrics, comparisons.
- [Maze difficulty study](docs/MAZE_DIFFICULTY.md): data generation, BFS oracle, difficulty (L, E) and exploratory results.
- [Wilson v2 dataset protocol](docs/DATASET_PROTOCOL_V2.md): symmetric difficulty, frozen training/test splits, exact-matched comparisons and PyTorch loading.
- [Roadmap](docs/ROADMAP.md): milestones and task order.
- [Collaboration](docs/COLLABORATION.md): two scientific research axes; discuss in issue #14.
- [Papers](papers/README.md): reading list and official PDF links.
- [GitHub issues](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues): executable backlog.

## Deliverables
First pilot by 1 December; main results target 15 December; final report (6–8 pages + references) and reproducible code due 31 December 2026. Written exam: 18 December.

## Status
The exploratory difficulty study compared three generators over 18,000 validated maze instances. Wilson v2 is now generated and frozen with 17,500 topology-disjoint instances across eight splits, including symmetric fixed-size difficulty contrasts and two larger-grid tests. Exact BFS labels, portable content IDs and a PyTorch dataset API are available. The [paired seed-42 T4 comparison](reports/wilson_v2_trio_42/README.md) measures the effect of block supervision, weight sharing and additional inference steps. The [horizon and M4 report](reports/phase2_m4/README.md) covers retention and learned answer selection on three seeds. Wilson v2 served as development data for these choices. The [final evaluation](reports/final_2026-12-29/README.md) then scored the chosen system once on 6,500 unseen mazes: on long paths, M2 with M4 solves 76.1%, against 57.3% for M2 at its training budget.

## Approach
1. Generate synthetic mazes and exact shortest-path labels with BFS.
2. Train a feedforward CNN, then a weight-tied recurrent CNN with final-only and intermediate supervision.
3. Sweep inference iterations without changing weights; assess ID and harder fixed-size OOD cases.
4. Compare at comparable parameter counts and separately at comparable compute budgets; report failures as well as successes.
5. If time allows, extend to larger grids and a TRM-inspired two-state model.

## Compute and setup
No guaranteed GPU: use CPU locally or Google Colab T4 if allocated. Start with the small pilot and time it before scaling. See [compute plan](docs/COMPUTE.md).

Download reference PDFs locally: `python scripts/download_papers.py`. Create the organization GitHub Projects board using [board setup](docs/PROJECT_BOARD.md) and `python scripts/setup_project.py` with authenticated GitHub CLI. The board is not yet created.
