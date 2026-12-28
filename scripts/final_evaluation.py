"""Draw the final mazes, evaluate the frozen system once, and write its tables (issue #20).

Examples:
    python -m scripts.final_evaluation build
    python -m scripts.final_evaluation run --solver primary-run2-42
    python -m scripts.final_evaluation report

`--rehearsal` runs the same code on the Wilson v2 development splits and writes to `outputs/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation import final
from src.evaluation.final_figure import plot_final
from src.training.horizon import load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "run", "report"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/final_evaluation.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/wilson_v2"))
    parser.add_argument("--solver", nargs="+", help="Solver names. Every solver of the protocol by default")
    parser.add_argument("--rehearsal", action="store_true", help="Use the development splits")
    args = parser.parse_args()

    protocol = final.load_protocol(args.protocol)
    base = Path("outputs/final_rehearsal") if args.rehearsal else Path("checkpoints") / protocol["name"]
    final_set, output = base / "mazes", base / "outcomes"
    report = base / "report" if args.rehearsal else Path("reports") / protocol["name"]
    if args.action == "build":
        excluded, digests = final.head_topologies(args.data_root, protocol["exclude_head_seeds"])
        record = final.build_final_set(protocol, args.data_root, final_set, excluded)
        print(json.dumps({"excluded_topologies": len(excluded), "head_streams": digests, **record}, indent=1))
    elif args.action == "run":
        names = args.solver or [final.solver_name(s) for s in protocol["solvers"]]
        chosen = [s for s in protocol["solvers"] if final.solver_name(s) in names]
        if len(chosen) != len(names):
            parser.error("Unknown solver name")
        data = {s: load_split(args.data_root, s)[1:] if args.rehearsal else final.load_final_split(final_set, s)
                for s in protocol["splits"]}
        for solver in chosen:
            print("Saved", final.evaluate_solver(protocol, solver, data, output), flush=True)
    else:
        if args.rehearsal:
            final_set.mkdir(parents=True, exist_ok=True)
            (final_set / "final_set.json").write_text("{}")
        print(final.write_results(protocol, final_set, output, report))
        if not args.rehearsal:
            plot_final(protocol, final_set, output, report / "final.png")


if __name__ == "__main__":
    main()
