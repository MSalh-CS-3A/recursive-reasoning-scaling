"""Score the full-size answer-memory models on development mazes. Run as python -m report.m3_full --weights DIR.

DIR is the checkpoints folder of the course Drive archive. Each threshold was calibrated on validation.
"""

import argparse
import csv
from pathlib import Path

import torch

from src.evaluation.final import file_sha256, load_final_split
from src.training.quality import answers, exact, load_solver

MODELS = {"M2": "m0-comparison/full/m2/42/01/best.pt", "M3 without gate": "memory/runs/exp_m3_ungated/42/01/best.pt",
          "M3": "memory/runs/exp_m3/42/01/best.pt"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/m3_pilot/full_seed42.csv"))
    args = parser.parse_args()
    rows = []
    for name, path in MODELS.items():
        model, threshold, saved = load_solver(args.weights / path)
        for split in ("test_ood_l", "test_ood_le"):
            x, y = load_final_split(Path("data/wilson_v2"), split)
            ok = torch.cat([torch.stack([exact(z, b) for _, _, z in answers(model, a, 16, threshold)], 1)
                            for a, b in zip(x.split(250), y.split(250), strict=True)])
            rows.append({"model": name, "seed": 42, "split": split, "n": len(x), "threshold": saved["selected_threshold"],
                         **{f"solved_at_{t}": int(ok[:, t-1].sum()) for t in (8, 10, 12, 16)},
                         "solved_at_8_and_16": int((ok[:, 7] & ok[:, 15]).sum()),
                         "solved_at_any_step_8_to_16": int(ok[:, 7:].any(1).sum()),
                         "weights_sha256": file_sha256(args.weights / path)})
            print({k: v for k, v in rows[-1].items() if k != "weights_sha256"}, flush=True)
    with args.output.open("w", newline="") as target:
        writer = csv.DictWriter(target, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
