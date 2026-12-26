"""Tabulate the M1/M2 stability trials from their sweep summaries (docs/STABILITY_TRIALS.md).

Example:
    python -m scripts.summarize_trials --sweeps-dir outputs/trials --output outputs/trials/summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.evaluation.trials import format_trials_markdown, summarize_trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweeps-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Optional Markdown file; a JSON file is written beside it")
    args = parser.parse_args()

    rows = summarize_trials(args.sweeps_dir)
    table = format_trials_markdown(rows)
    print(table)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table + "\n", encoding="utf-8")
        args.output.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
