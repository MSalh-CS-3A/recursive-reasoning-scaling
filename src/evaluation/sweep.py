"""Frozen-checkpoint ID/OOD inference scaling sweep and diagnostics (issue #7).

Implements the evaluation sweep specified in docs/LOSS_AND_EVALUATION.md,
docs/MODEL_INTERFACE.md, docs/DATASET_PROTOCOL_V2.md, and issue #20:
- Evaluates M0 once per batch; evaluates M1/M2 in a single max-budget forward pass
  for exact integer first-success (1..T_max) and sparse reported budgets [1,2,4,8,16,32,64].
- Reports scaling gain S(t) - S(T_train), step-to-step and T_train-anchored overthinking,
  per-difficulty-cell metrics, exact-matched contrast curves (matched_comparisons.csv),
  and correlations of first-success iteration with L, E_min, E_sg, E_gs, E_bi, half_L, D.
- Benchmarks latency and peak GPU memory separately at each budget (warmup + sync).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MazeDataset
from src.evaluation.metrics import (
    evaluate_batch,
    evaluate_iterations,
    evaluate_sample,
    prob_to_logit,
)
from src.models import (
    build_model,
    check_model_contract,
    count_parameters,
    estimate_conv_macs,
    select_iterations,
)
from src.revision import git_commit_sha


def _resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)

DEFAULT_TEST_SPLITS: tuple[str, ...] = (
    "test_id",
    "test_ood_l",
    "test_ood_e",
    "test_ood_le",
    "test_size_21",
    "test_size_31",
)
DEFAULT_BUDGETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
STRATEGY_DESCRIPTORS: tuple[str, ...] = ("L", "E_min", "E_sg", "E_gs", "E_bi", "half_L", "D")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks in pure NumPy (no SciPy dependency)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    return _pearson(_rankdata(x), _rankdata(y))


def load_frozen_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    """Load a frozen `best.pt` checkpoint and reconstruct the model in eval mode."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    config = ckpt["config"]
    model = build_model(config["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def compute_strategy_correlations(per_example_rows: Sequence[dict]) -> dict:
    """Relate exact first-success iteration to algorithmic difficulty descriptors."""
    total = len(per_example_rows)
    solved_rows = [r for r in per_example_rows if r.get("first_exact_success") is not None]
    n_solved = len(solved_rows)
    n_censored = total - n_solved

    result: dict = {
        "n_total": total,
        "n_solved": n_solved,
        "n_censored": n_censored,
        "censoring_rate": (n_censored / total) if total > 0 else None,
        "first_success_quantiles": None,
        "correlations": {},
    }
    if n_solved == 0:
        return result

    t_first = np.array([float(r["first_exact_success"]) for r in solved_rows], dtype=np.float64)
    result["first_success_quantiles"] = {
        "p10": float(np.quantile(t_first, 0.1)),
        "median": float(np.quantile(t_first, 0.5)),
        "p90": float(np.quantile(t_first, 0.9)),
        "mean": float(np.mean(t_first)),
    }
    for key in STRATEGY_DESCRIPTORS:
        if all(key in r and r[key] is not None for r in solved_rows):
            vals = np.array([float(r[key]) for r in solved_rows], dtype=np.float64)
            result["correlations"][key] = {
                "pearson": _pearson(t_first, vals),
                "spearman": _spearman(t_first, vals),
            }
    return result


def evaluate_matched_contrasts(
    per_example_by_key: dict[tuple[str, str], dict],
    matched_csv_path: Path | str,
    budgets: Sequence[int],
) -> dict:
    """Compute solve-rate and IoU curves on the pre-frozen exact-matched contrasts."""
    path = Path(matched_csv_path)
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["split"], row["id"])
        if key in per_example_by_key:
            grouped[(row["comparison"], row["level"])].append(per_example_by_key[key])

    output: dict[str, dict] = {}
    for (comparison, level), records in sorted(grouped.items()):
        level_entry: dict = {"n": len(records), "by_budget": {}}
        for budget in budgets:
            b_key = str(int(budget))
            strict_vals = [rec["strict_by_budget"][b_key] for rec in records if b_key in rec["strict_by_budget"]]
            iou_vals = [rec["iou_by_budget"][b_key] for rec in records if b_key in rec["iou_by_budget"]]
            if strict_vals:
                level_entry["by_budget"][b_key] = {
                    "strict_solve_rate": float(np.mean(strict_vals)),
                    "mean_iou": float(np.mean(iou_vals)),
                }
        output.setdefault(comparison, {})[level] = level_entry
    return output


@torch.no_grad()
def benchmark_inference_latency(
    model: torch.nn.Module,
    grid_size: int,
    budgets: Sequence[int],
    device: torch.device,
    is_iterative: bool,
    batch_size: int = 64,
    warmup: int = 10,
    repeats: int = 50,
) -> list[dict]:
    """Measure wall-clock latency, peak VRAM and MACs separately for each budget."""
    model.eval()
    x = torch.randn(batch_size, 3, grid_size, grid_size, device=device)
    active_budgets = [int(b) for b in budgets] if is_iterative else [1]
    records = []

    for budget in active_budgets:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(x, steps=budget) if is_iterative else model(x)
        _sync(device)

        times = []
        for _ in range(repeats):
            start = perf_counter()
            _ = model(x, steps=budget) if is_iterative else model(x)
            _sync(device)
            times.append(perf_counter() - start)

        median_ms = float(np.median(times)) * 1000.0
        peak_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
            if device.type == "cuda"
            else None
        )
        macs = estimate_conv_macs(
            model,
            input_shape=(1, 3, grid_size, grid_size),
            steps=budget if is_iterative else None,
        )
        records.append({
            "grid_size": int(grid_size),
            "batch_size": int(batch_size),
            "budget": int(budget) if is_iterative else None,
            "median_batch_ms": round(median_ms, 3),
            "ms_per_sample": round(median_ms / batch_size, 4),
            "samples_per_sec": round(batch_size / (median_ms / 1000.0), 1),
            "peak_gpu_memory_mb": peak_mb,
            "estimated_conv_macs_per_sample": macs,
        })
    return records


@torch.no_grad()
def _evaluate_split_for_threshold(
    model: torch.nn.Module,
    dataset: MazeDataset,
    split_name: str,
    device: torch.device,
    is_iterative: bool,
    budgets: Sequence[int],
    train_iterations: int | None,
    prob_threshold: float,
    batch_size: int,
) -> tuple[dict, list[dict]]:
    """Evaluate one frozen dataset split at one probability threshold."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    logit_tau = prob_to_logit(prob_threshold)
    max_budget = max(budgets) if is_iterative else 1

    xs_all, ys_all, seq_all = [], [], []
    meta_rows: list[dict] = []
    for x, y, meta in loader:
        x_dev = x.to(device)
        if is_iterative:
            out = model(x_dev, steps=max_budget, return_all=True).cpu()
        else:
            out = model(x_dev).cpu()
        xs_all.append(x)
        ys_all.append(y)
        seq_all.append(out)

        bsz = x.shape[0]
        for idx in range(bsz):
            row = {k: (v[idx].item() if hasattr(v[idx], "item") else v[idx]) for k, v in meta.items()}
            meta_rows.append(row)

    x_cat = torch.cat(xs_all, dim=0)
    y_cat = torch.cat(ys_all, dim=0)
    out_cat = torch.cat(seq_all, dim=0)
    opt_lengths = [int(r["L"]) for r in meta_rows]

    per_example_rows: list[dict] = []

    if not is_iterative:
        summary, records = evaluate_batch(
            x_cat, y_cat, out_cat, logit_threshold=logit_tau, optimal_lengths=opt_lengths
        )
        per_cell = _aggregate_by_cell(meta_rows, records)
        for meta_row, rec in zip(meta_rows, records, strict=True):
            per_example_rows.append({
                "split": split_name,
                "id": str(meta_row["id"]),
                "size": int(meta_row["size"]),
                "difficulty_cell": str(meta_row["difficulty_cell"]),
                **{k: int(meta_row[k]) for k in STRATEGY_DESCRIPTORS if k in meta_row},
                "first_exact_success": 1 if rec["strict_valid"] else None,
                "strict_by_budget": {"1": int(rec["strict_valid"])},
                "iou_by_budget": {"1": float(rec["iou"])},
            })
        return {
            "split": split_name,
            "n": len(meta_rows),
            "is_iterative": False,
            "probability_threshold": prob_threshold,
            "summary": summary,
            "by_cell": per_cell,
        }, per_example_rows

    # Iterative model: one max_budget pass yields BOTH exact integer 1..max_budget
    # first-success AND sparse budget curves via select_iterations.
    n_samples = x_cat.shape[0]
    first_exact_success: list[int | None] = [None] * n_samples
    x_np = x_cat.numpy()
    y_np = y_cat.numpy()
    seq_np = out_cat.numpy()
    for i in range(n_samples):
        for step_idx in range(max_budget):
            rec = evaluate_sample(
                x_np[i], y_np[i], seq_np[i, step_idx], logit_threshold=logit_tau, optimal_length=opt_lengths[i]
            )
            if rec["strict_valid"]:
                first_exact_success[i] = step_idx + 1
                break

    selected_seq = select_iterations(out_cat, budgets)
    anchor = train_iterations if (train_iterations is not None and train_iterations in budgets) else None
    iter_report = evaluate_iterations(
        x_cat,
        y_cat,
        selected_seq,
        iterations=budgets,
        logit_threshold=logit_tau,
        optimal_lengths=opt_lengths,
        train_iterations=anchor,
    )

    # Compute scaling gain S(t) - S(T_train) in percentage points.
    scaling_gain_pp: dict[str, float] = {}
    if anchor is not None:
        base_rate = next(
            step["strict_solve_rate"] for step in iter_report["per_step"] if step["iteration"] == anchor
        )
        for step in iter_report["per_step"]:
            t_val = step["iteration"]
            if t_val >= anchor:
                scaling_gain_pp[str(t_val)] = round((step["strict_solve_rate"] - base_rate) * 100.0, 3)

    # Collect per-example strict & IoU at each reported budget + per-cell summary at max budget & anchor.
    strict_per_budget: dict[str, list[int]] = {}
    iou_per_budget: dict[str, list[float]] = {}
    by_cell_by_budget: dict[str, dict] = {}
    for b_idx, budget in enumerate(budgets):
        b_key = str(int(budget))
        _, b_records = evaluate_batch(
            x_cat, y_cat, selected_seq[:, b_idx], logit_threshold=logit_tau, optimal_lengths=opt_lengths
        )
        strict_per_budget[b_key] = [int(r["strict_valid"]) for r in b_records]
        iou_per_budget[b_key] = [float(r["iou"]) for r in b_records]
        by_cell_by_budget[b_key] = _aggregate_by_cell(meta_rows, b_records)

    for i, meta_row in enumerate(meta_rows):
        per_example_rows.append({
            "split": split_name,
            "id": str(meta_row["id"]),
            "size": int(meta_row["size"]),
            "difficulty_cell": str(meta_row["difficulty_cell"]),
            **{k: int(meta_row[k]) for k in STRATEGY_DESCRIPTORS if k in meta_row},
            "first_exact_success": first_exact_success[i],
            "strict_by_budget": {str(int(b)): strict_per_budget[str(int(b))][i] for b in budgets},
            "iou_by_budget": {str(int(b)): iou_per_budget[str(int(b))][i] for b in budgets},
        })

    strategy = compute_strategy_correlations(per_example_rows)
    return {
        "split": split_name,
        "n": n_samples,
        "is_iterative": True,
        "probability_threshold": prob_threshold,
        "budgets": [int(b) for b in budgets],
        "train_iterations": anchor,
        "per_step": iter_report["per_step"],
        "scaling_gain_pp_from_train": scaling_gain_pp,
        "transitions": iter_report["transitions"],
        "overthinking_from_train": iter_report.get("overthinking_from_train"),
        "ever_strict_rate_on_budgets": iter_report["ever_strict_rate"],
        "final_strict_rate": iter_report["final_strict_rate"],
        "exact_first_success_strategy": strategy,
        "by_cell_by_budget": by_cell_by_budget,
    }, per_example_rows


def _aggregate_by_cell(meta_rows: Sequence[dict], records: Sequence[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for meta_row, rec in zip(meta_rows, records, strict=True):
        grouped[str(meta_row["difficulty_cell"])].append(rec)
    summary = {}
    for cell, recs in sorted(grouped.items()):
        summary[cell] = {
            "n": len(recs),
            "strict_solve_rate": float(np.mean([r["strict_valid"] for r in recs])),
            "optimal_solve_rate": float(np.mean([r["optimal"] for r in recs])),
            "mean_iou": float(np.mean([r["iou"] for r in recs])),
        }
    return summary


def evaluate_checkpoint_sweep(
    checkpoint_path: Path | str,
    dataset_root: Path | str,
    output_dir: Path | str,
    *,
    splits: Sequence[str] = DEFAULT_TEST_SPLITS,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    batch_size: int = 64,
    device: str = "auto",
    thresholds: Sequence[float] | None = None,
    latency_warmup: int = 10,
    latency_repeats: int = 50,
    per_cell_limit: int | None = None,
    measure_latency: bool = True,
) -> dict:
    """Run the full frozen-checkpoint ID/OOD inference scaling sweep and export results."""
    dev = _resolve_device(device)
    model, ckpt = load_frozen_checkpoint(checkpoint_path, dev)
    config = ckpt["config"]
    train_iterations = config.get("model", {}).get("train_iterations")
    train_iterations = None if train_iterations is None else int(train_iterations)

    sample_x = torch.zeros(2, 3, 15, 15, device=dev)
    is_iterative = check_model_contract(model, sample_x, steps=2)

    selected_tau = float(ckpt.get("selected_threshold", 0.5))
    if thresholds is None:
        eval_thresholds = [selected_tau] if abs(selected_tau - 0.5) < 1e-9 else [selected_tau, 0.5]
    else:
        eval_thresholds = [float(t) for t in thresholds]

    root = Path(dataset_root)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    active_budgets = [int(b) for b in budgets] if is_iterative else [1]
    results_by_threshold: dict[str, dict] = {}
    grid_sizes_seen: set[int] = set()

    for tau in eval_thresholds:
        tau_key = f"{tau:.1f}"
        split_reports: dict[str, dict] = {}
        all_example_rows: list[dict] = []
        by_key: dict[tuple[str, str], dict] = {}

        for split_name in splits:
            ds = MazeDataset(root, split=split_name, per_cell_limit=per_cell_limit)
            grid_sizes_seen.add(int(ds[0][0].shape[-1]))
            split_report, example_rows = _evaluate_split_for_threshold(
                model=model,
                dataset=ds,
                split_name=split_name,
                device=dev,
                is_iterative=is_iterative,
                budgets=active_budgets,
                train_iterations=train_iterations,
                prob_threshold=tau,
                batch_size=batch_size,
            )
            split_reports[split_name] = split_report
            all_example_rows.extend(example_rows)
            for row in example_rows:
                by_key[(row["split"], row["id"])] = row

        matched = evaluate_matched_contrasts(
            by_key, root / "matched_comparisons.csv", budgets=active_budgets
        )
        overall_strategy = compute_strategy_correlations(all_example_rows) if is_iterative else None

        results_by_threshold[tau_key] = {
            "probability_threshold": tau,
            "is_selected_threshold": abs(tau - selected_tau) < 1e-9,
            "splits": split_reports,
            "matched_contrasts": matched,
            "overall_strategy_correlations": overall_strategy,
        }

        if abs(tau - selected_tau) < 1e-9:
            _write_per_example_csv(out_path / "per_example_predictions.csv", all_example_rows, active_budgets)

    latency_records: list[dict] = []
    if measure_latency:
        for gsize in sorted(grid_sizes_seen or {15}):
            latency_records.extend(
                benchmark_inference_latency(
                    model=model,
                    grid_size=gsize,
                    budgets=active_budgets,
                    device=dev,
                    is_iterative=is_iterative,
                    batch_size=min(batch_size, 64),
                    warmup=latency_warmup,
                    repeats=latency_repeats,
                )
            )

    full_report = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit_sha(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_git_commit": ckpt.get("git_commit"),
        "dataset_id": ckpt.get("dataset_id"),
        "model_name": config.get("model", {}).get("name"),
        # Full training config, so variants of one model family can be told apart.
        "config": config,
        "supervision": config.get("training", {}).get("supervision", "final"),
        "seed": config.get("seed"),
        "params": count_parameters(model),
        "is_iterative": is_iterative,
        "train_iterations": train_iterations,
        "selected_threshold": selected_tau,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "evaluated_budgets": active_budgets,
        "results_by_threshold": results_by_threshold,
        "latency_benchmarks": latency_records,
    }
    (out_path / "sweep_summary.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    return full_report


def _write_per_example_csv(path: Path, rows: Sequence[dict], budgets: Sequence[int]) -> None:
    if not rows:
        return
    fieldnames = [
        "split",
        "id",
        "size",
        "difficulty_cell",
        *STRATEGY_DESCRIPTORS,
        "first_exact_success",
        *[f"strict_t{b}" for b in budgets],
        *[f"iou_t{b}" for b in budgets],
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {
                "split": row["split"],
                "id": row["id"],
                "size": row["size"],
                "difficulty_cell": row["difficulty_cell"],
                **{k: row.get(k) for k in STRATEGY_DESCRIPTORS},
                "first_exact_success": row["first_exact_success"],
            }
            for b in budgets:
                b_key = str(int(b))
                flat[f"strict_t{b}"] = row["strict_by_budget"].get(b_key)
                flat[f"iou_t{b}"] = round(float(row["iou_by_budget"][b_key]), 6) if b_key in row["iou_by_budget"] else None
            writer.writerow(flat)
