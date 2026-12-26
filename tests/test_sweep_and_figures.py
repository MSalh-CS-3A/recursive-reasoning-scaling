"""Integration tests for ID/OOD inference sweeps, matched contrasts, latency and figures (issues #7, #8, #9)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.difficulty import symmetric_difficulty
from src.data.maze import (
    features,
    generate_maze,
    path_mask,
    sample_endpoints,
    solve_bfs,
)
from src.evaluation.plotting import (
    aggregate_multi_seed_sweeps,
    format_gains_regressions_markdown,
    format_summary_markdown,
    generate_all_report_artifacts,
    plot_latency_frontier,
    plot_overthinking_comparison,
    plot_qualitative_trajectory,
)
from src.evaluation.sweep import (
    compute_strategy_correlations,
    evaluate_checkpoint_sweep,
)
from src.models import build_model
from src.training import seed_model_init, train_model


def _write_mini_wilson_dataset(root: Path, dataset_id: str = "mini-test-id") -> None:
    """Create a tiny valid Wilson-v2-compatible dataset directory with matched_comparisons.csv."""
    root.mkdir(parents=True, exist_ok=True)
    splits_spec = {
        "train": (15, 4),
        "validation": (15, 2),
        "test_id": (15, 3),
        "test_ood_l": (15, 3),
        "test_size_21": (21, 2),
    }
    meta_splits = {}
    all_test_rows = {}
    seed_cursor = 1000

    for split_name, (size, count) in splits_spec.items():
        x = np.zeros((count, 3, size, size), dtype=np.uint8)
        y = np.zeros((count, 1, size, size), dtype=np.uint8)
        rows = []
        for idx in range(count):
            seed_cursor += 1
            walls = generate_maze(size, "wilson", seed_cursor)
            start, goal = sample_endpoints(size, seed_cursor + 50000)
            fwd = solve_bfs(walls, start, goal)
            rev = solve_bfs(walls, goal, start)
            sym = symmetric_difficulty(fwd, rev)
            feat = features(walls, fwd)
            x[idx, 0] = walls
            x[idx, 1, start[0], start[1]] = 1
            x[idx, 2, goal[0], goal[1]] = 1
            y[idx, 0] = path_mask(size, fwd.path)
            rows.append({
                "id": f"mini-{split_name}-{idx:03d}",
                "split": split_name,
                "array_index": idx,
                "candidate_index": idx,
                "size": size,
                "generator": "wilson",
                "topology_seed": str(seed_cursor),
                "endpoint_seed": str(seed_cursor + 50000),
                "start_row": start[0],
                "start_col": start[1],
                "goal_row": goal[0],
                "goal_col": goal[1],
                "difficulty_cell": "low-low" if split_name != "test_ood_l" else "high-low",
                **feat,
                **sym,
            })
        np.savez_compressed(root / f"{split_name}.npz", x=x, y=y)
        with (root / f"{split_name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        meta_splits[split_name] = {"n": count, "size": size, "x_shape": list(x.shape), "y_shape": list(y.shape)}
        all_test_rows[split_name] = rows

    (root / "dataset.json").write_text(
        json.dumps({"dataset_id": dataset_id, "splits": meta_splits}, indent=2),
        encoding="utf-8",
    )

    match_rows = [
        {
            "comparison": "vary_L_at_low_E",
            "match_id": "vary_L_at_low_E:10:0",
            "level": "low",
            "split": "test_id",
            "id": all_test_rows["test_id"][0]["id"],
            "size": 15,
            "L": all_test_rows["test_id"][0]["L"],
            "E_min": all_test_rows["test_id"][0]["E_min"],
        },
        {
            "comparison": "vary_L_at_low_E",
            "match_id": "vary_L_at_low_E:10:0",
            "level": "high",
            "split": "test_ood_l",
            "id": all_test_rows["test_ood_l"][0]["id"],
            "size": 15,
            "L": all_test_rows["test_ood_l"][0]["L"],
            "E_min": all_test_rows["test_ood_l"][0]["E_min"],
        },
    ]
    with (root / "matched_comparisons.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(match_rows[0].keys()))
        writer.writeheader()
        writer.writerows(match_rows)


def test_strategy_correlations_handles_solved_and_censored():
    rows = [
        {"first_exact_success": 2, "L": 10, "E_min": 5, "E_sg": 5, "E_gs": 6, "E_bi": 4, "half_L": 5, "D": 8},
        {"first_exact_success": 4, "L": 20, "E_min": 15, "E_sg": 15, "E_gs": 20, "E_bi": 12, "half_L": 10, "D": 6},
        {"first_exact_success": 6, "L": 30, "E_min": 25, "E_sg": 25, "E_gs": 28, "E_bi": 20, "half_L": 15, "D": 4},
        {"first_exact_success": None, "L": 40, "E_min": 35, "E_sg": 35, "E_gs": 40, "E_bi": 30, "half_L": 20, "D": 2},
    ]
    res = compute_strategy_correlations(rows)
    assert res["n_total"] == 4
    assert res["n_solved"] == 3
    assert res["n_censored"] == 1
    assert res["censoring_rate"] == pytest.approx(0.25)
    assert res["correlations"]["L"]["pearson"] == pytest.approx(1.0)
    assert res["correlations"]["L"]["spearman"] == pytest.approx(1.0)
    assert res["correlations"]["D"]["pearson"] == pytest.approx(-1.0)


def test_full_sweep_csv_schema_dataset_check_and_duplicate_guard(tmp_path):
    from src.data.dataset import MazeDataset

    data_root = tmp_path / "mini_wilson"
    _write_mini_wilson_dataset(data_root, dataset_id="mini-test-id")
    wrong_root = tmp_path / "wrong_wilson"
    _write_mini_wilson_dataset(wrong_root, dataset_id="different-dataset-id")

    train_ds = MazeDataset(data_root, "train")
    val_ds = MazeDataset(data_root, "validation")

    sweeps_dir = tmp_path / "sweeps" / "full"
    for model_name, supervision in (("m0_params", "final"), ("m2", "mean")):
        cfg = {
            "seed": 42,
            "model": {"name": model_name, "hidden_channels": 8, "num_blocks": 2, "train_iterations": 2},
            "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
            "training": {
                "optimizer": "adamw",
                "learning_rate": 0.01,
                "batch_size": 2,
                "max_epochs": 1,
                "supervision": supervision,
            },
            "compute": {"device": "cpu", "checkpoint_resume": False},
            "evaluation": {"probability_threshold": 0.5},
        }
        seed_model_init(42)
        model = build_model(cfg["model"])
        run_dir = tmp_path / "runs" / model_name
        train_model(model, train_ds, val_ds, cfg, run_dir)

        # Checkpoint dataset_id mismatch must raise ValueError.
        with pytest.raises(ValueError, match="Dataset ID mismatch"):
            evaluate_checkpoint_sweep(
                checkpoint_path=run_dir / "best.pt",
                dataset_root=wrong_root,
                output_dir=tmp_path / "bad_sweep",
                splits=("test_id",),
                budgets=(1, 2),
                device="cpu",
                measure_latency=False,
            )

        sweep_out = sweeps_dir / model_name
        report = evaluate_checkpoint_sweep(
            checkpoint_path=run_dir / "best.pt",
            dataset_root=data_root,
            output_dir=sweep_out,
            splits=("test_id", "test_ood_l", "test_size_21"),
            budgets=(1, 2, 4),
            batch_size=2,
            device="cpu",
            latency_warmup=1,
            latency_repeats=2,
        )
        assert (sweep_out / "sweep_summary.json").exists()
        csv_path = sweep_out / "per_example_predictions.csv"
        assert csv_path.exists()
        with csv_path.open(newline="", encoding="utf-8") as stream:
            csv_rows = list(csv.DictReader(stream))
        assert csv_rows
        required_cols = {
            "run_id",
            "model_name",
            "seed",
            "split",
            "maze_id",
            "steps",
            "threshold_policy",
            "solved",
            "iou",
            "failure_reason",
            "failure_flags",
            "first_exact_success",
        }
        assert required_cols.issubset(csv_rows[0].keys())
        policies = {r["threshold_policy"] for r in csv_rows}
        assert policies == {"calibrated", "fixed_0.5"}

        if model_name == "m0_params":
            assert {r["steps"] for r in csv_rows} == {"fixed"}
            assert {r["first_exact_success"] for r in csv_rows} == {"NA"}
        else:
            assert {r["steps"] for r in csv_rows} == {"1", "2", "4"}
            x0, y0, _ = val_ds[0]
            fig_path = plot_qualitative_trajectory(
                model, x0, y0, budgets=(1, 2, 4), prob_threshold=0.5, output_path=tmp_path / "traj.png"
            )
            assert fig_path.exists() and fig_path.stat().st_size > 0

        assert report["is_iterative"] is (model_name == "m2")
        matched = report["results_by_policy"]["calibrated"]["matched_contrasts"]
        assert "vary_L_at_low_E" in matched
        assert set(matched["vary_L_at_low_E"].keys()) == {"low", "high"}

    # Duplicate (model, seed) must raise ValueError instead of inflating seed count.
    m2_sweep = sweeps_dir / "m2" / "sweep_summary.json"
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_multi_seed_sweeps([m2_sweep, m2_sweep])

    report_dir = tmp_path / "report"
    agg = generate_all_report_artifacts(
        sweeps_dir=tmp_path / "sweeps",
        phase="full",
        output_dir=report_dir,
        train_iterations=2,
    )
    assert set(agg.keys()) == {"m0_params", "m2"}
    assert (report_dir / "multi_seed_summary.json").exists()
    tables_md = (report_dir / "summary_tables.md").read_text(encoding="utf-8")
    assert "Gains vs 2" in tables_md
    assert "Regressions vs 2" in tables_md
    assert "| `m2` | " in tables_md and "| 42 |" in tables_md
    assert (report_dir / "scaling_curves.png").exists()
    assert (report_dir / "overthinking_comparison.png").exists()
    assert (report_dir / "compute_frontier_test_id.png").exists()
    assert (report_dir / "latency_frontier_test_id.png").exists()

    # Verify direct plotting helpers and markdown formatting.
    lat_fig = plot_latency_frontier(agg, tmp_path / "lat_check.png", split_name="test_id")
    ot_fig = plot_overthinking_comparison(agg, tmp_path / "ot_check.png", train_iterations=2, target_budget=4)
    assert lat_fig.exists() and ot_fig.exists()
    assert "42" in format_summary_markdown(agg, target_budget=2)
    assert "Gains vs 2" in format_gains_regressions_markdown(agg, train_iterations=2)
    assert torch.isfinite(torch.tensor(agg["m2"]["splits"]["test_id"]["by_budget"]["2"]["strict_solve_rate"]["mean"]))
