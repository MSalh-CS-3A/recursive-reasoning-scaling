"""Frozen-checkpoint ID/OOD inference scaling sweep and diagnostics (issue #7).

Implements the evaluation sweep specified in docs/LOSS_AND_EVALUATION.md,
docs/MODEL_INTERFACE.md, docs/DATASET_PROTOCOL_V2.md, and issue #20:
- Verifies checkpoint `dataset_id` against the loaded Wilson v2 dataset.
- Runs one forward pass per split (max budget for M1/M2, single pass for M0)
  and evaluates both the frozen calibrated threshold and the fixed 0.5 reference.
- Reports exact integer first-success (1..T_max), sparse reported budgets [1..64],
  scaling gain S(t) - S(T_train), step-to-step and T_train-anchored gains/regressions,
  per-difficulty-cell metrics, exact-matched contrast curves (matched_comparisons.csv),
  and correlations of first-success with L, E_min, E_sg, E_gs, E_bi, half_L, D.
- Exports joinable per-example CSV rows (issue #20 §6) with `run_id`, `seed`,
  `threshold_policy`, `steps` (`fixed` for M0), `solved`, `iou`, `failure_reason`,
  and `failure_flags`.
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
from src.evaluation.answer_memory import compare_readouts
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


def _resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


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


def _infer_run_id(checkpoint_path: Path, ckpt: dict) -> str:
    if ckpt.get("run_id"):
        return str(ckpt["run_id"])
    meta_path = checkpoint_path.parent / "run_metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("run_id"):
                return str(meta["run_id"])
        except (OSError, json.JSONDecodeError):
            pass
    model_name = ckpt.get("config", {}).get("model", {}).get("name", "model")
    seed = ckpt.get("config", {}).get("seed", "unknown")
    return f"{model_name}-seed{seed}"


def compute_strategy_correlations(per_example_rows: Sequence[dict]) -> dict:
    """Relate exact first-success iteration to algorithmic difficulty descriptors."""
    total = len(per_example_rows)
    solved_rows = [
        r
        for r in per_example_rows
        if r.get("first_exact_success") is not None and r.get("first_exact_success") != "NA"
    ]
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
    budgets: Sequence[int | str],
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
            b_key = str(budget)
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
def _run_split_forward(
    model: torch.nn.Module,
    dataset: MazeDataset,
    device: torch.device,
    is_iterative: bool,
    max_budget: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Run one forward pass over a split so multiple threshold policies reuse logits."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    xs_all, ys_all, seq_all = [], [], []
    meta_rows: list[dict] = []
    for x, y, meta in loader:
        x_dev = x.to(device)
        out = model(x_dev, steps=max_budget, return_all=True).cpu() if is_iterative else model(x_dev).cpu()
        xs_all.append(x)
        ys_all.append(y)
        seq_all.append(out)

        bsz = x.shape[0]
        for idx in range(bsz):
            row = {k: (v[idx].item() if hasattr(v[idx], "item") else v[idx]) for k, v in meta.items()}
            meta_rows.append(row)

    return torch.cat(xs_all, dim=0), torch.cat(ys_all, dim=0), torch.cat(seq_all, dim=0), meta_rows


def _evaluate_cached_split(
    x_cat: torch.Tensor,
    y_cat: torch.Tensor,
    out_cat: torch.Tensor,
    meta_rows: Sequence[dict],
    split_name: str,
    is_iterative: bool,
    budgets: Sequence[int],
    train_iterations: int | None,
    prob_threshold: float,
    threshold_policy: str,
    run_id: str,
    model_name: str,
    seed: int | None,
) -> tuple[dict, list[dict], list[dict]]:
    """Evaluate cached logits at one threshold policy and build long-format CSV rows."""
    logit_tau = prob_to_logit(prob_threshold)
    opt_lengths = [int(r["L"]) for r in meta_rows]
    max_budget = max(budgets) if is_iterative else 1

    per_example_summary_rows: list[dict] = []
    csv_rows: list[dict] = []

    if not is_iterative:
        summary, records = evaluate_batch(
            x_cat, y_cat, out_cat, logit_threshold=logit_tau, optimal_lengths=opt_lengths
        )
        per_cell = _aggregate_by_cell(meta_rows, records)
        for meta_row, rec in zip(meta_rows, records, strict=True):
            desc = {k: int(meta_row[k]) for k in STRATEGY_DESCRIPTORS if k in meta_row}
            per_example_summary_rows.append({
                "split": split_name,
                "id": str(meta_row["id"]),
                "size": int(meta_row["size"]),
                "difficulty_cell": str(meta_row["difficulty_cell"]),
                **desc,
                "first_exact_success": "NA",
                "strict_by_budget": {"fixed": int(rec["strict_valid"])},
                "iou_by_budget": {"fixed": float(rec["iou"])},
            })
            csv_rows.append({
                "run_id": run_id,
                "model_name": model_name,
                "seed": seed,
                "split": split_name,
                "maze_id": str(meta_row["id"]),
                "size": int(meta_row["size"]),
                "difficulty_cell": str(meta_row["difficulty_cell"]),
                **desc,
                "steps": "fixed",
                "threshold_policy": threshold_policy,
                "probability_threshold": prob_threshold,
                "solved": int(rec["strict_valid"]),
                "optimal": int(rec["optimal"]),
                "iou": round(float(rec["iou"]), 6),
                "failure_reason": rec["failure_reason"] or "",
                "failure_flags": ";".join(rec["failure_flags"]),
                "first_exact_success": "NA",
            })
        return (
            {
                "split": split_name,
                "n": len(meta_rows),
                "is_iterative": False,
                "threshold_policy": threshold_policy,
                "probability_threshold": prob_threshold,
                "summary": summary,
                "by_cell": per_cell,
            },
            per_example_summary_rows,
            csv_rows,
        )

    # Iterative model: exact integer 1..max_budget first-success + sparse reported budgets.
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

    scaling_gain_pp: dict[str, float] = {}
    if anchor is not None:
        base_rate = next(
            step["strict_solve_rate"] for step in iter_report["per_step"] if step["iteration"] == anchor
        )
        for step in iter_report["per_step"]:
            t_val = step["iteration"]
            if t_val >= anchor:
                scaling_gain_pp[str(t_val)] = round((step["strict_solve_rate"] - base_rate) * 100.0, 3)

    strict_per_budget: dict[str, list[int]] = {}
    iou_per_budget: dict[str, list[float]] = {}
    by_cell_by_budget: dict[str, dict] = {}
    records_by_budget: dict[int, list[dict]] = {}
    for b_idx, budget in enumerate(budgets):
        b_int = int(budget)
        b_key = str(b_int)
        _, b_records = evaluate_batch(
            x_cat, y_cat, selected_seq[:, b_idx], logit_threshold=logit_tau, optimal_lengths=opt_lengths
        )
        records_by_budget[b_int] = b_records
        strict_per_budget[b_key] = [int(r["strict_valid"]) for r in b_records]
        iou_per_budget[b_key] = [float(r["iou"]) for r in b_records]
        by_cell_by_budget[b_key] = _aggregate_by_cell(meta_rows, b_records)

    for i, meta_row in enumerate(meta_rows):
        desc = {k: int(meta_row[k]) for k in STRATEGY_DESCRIPTORS if k in meta_row}
        per_example_summary_rows.append({
            "split": split_name,
            "id": str(meta_row["id"]),
            "size": int(meta_row["size"]),
            "difficulty_cell": str(meta_row["difficulty_cell"]),
            **desc,
            "first_exact_success": first_exact_success[i],
            "strict_by_budget": {str(int(b)): strict_per_budget[str(int(b))][i] for b in budgets},
            "iou_by_budget": {str(int(b)): iou_per_budget[str(int(b))][i] for b in budgets},
        })
        for budget in budgets:
            b_int = int(budget)
            rec = records_by_budget[b_int][i]
            csv_rows.append({
                "run_id": run_id,
                "model_name": model_name,
                "seed": seed,
                "split": split_name,
                "maze_id": str(meta_row["id"]),
                "size": int(meta_row["size"]),
                "difficulty_cell": str(meta_row["difficulty_cell"]),
                **desc,
                "steps": b_int,
                "threshold_policy": threshold_policy,
                "probability_threshold": prob_threshold,
                "solved": int(rec["strict_valid"]),
                "optimal": int(rec["optimal"]),
                "iou": round(float(rec["iou"]), 6),
                "failure_reason": rec["failure_reason"] or "",
                "failure_flags": ";".join(rec["failure_flags"]),
                "first_exact_success": "" if first_exact_success[i] is None else first_exact_success[i],
            })

    strategy = compute_strategy_correlations(per_example_summary_rows)
    return (
        {
            "split": split_name,
            "n": n_samples,
            "is_iterative": True,
            "threshold_policy": threshold_policy,
            "probability_threshold": prob_threshold,
            "budgets": [int(b) for b in budgets],
            "train_iterations": anchor,
            "per_step": iter_report["per_step"],
            "scaling_gain_pp_from_train": scaling_gain_pp,
            "transitions": iter_report["transitions"],
            "overthinking_from_train": iter_report.get("overthinking_from_train"),
            "ever_strict_rate_oracle": iter_report["ever_strict_rate"],
            "final_strict_rate": iter_report["final_strict_rate"],
            "exact_first_success_strategy": strategy,
            "by_cell_by_budget": by_cell_by_budget,
        },
        per_example_summary_rows,
        csv_rows,
    )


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
    compare_confidence: bool = False,
) -> dict:
    """Run the full frozen-checkpoint ID/OOD inference scaling sweep and export results."""
    ckpt_file = Path(checkpoint_path)
    dev = _resolve_device(device)
    model, ckpt = load_frozen_checkpoint(ckpt_file, dev)
    config = ckpt["config"]
    model_name = str(config.get("model", {}).get("name", "model"))
    seed = config.get("seed")
    run_id = _infer_run_id(ckpt_file, ckpt)
    train_iterations = config.get("model", {}).get("train_iterations")
    train_iterations = None if train_iterations is None else int(train_iterations)

    sample_x = torch.zeros(2, 3, 15, 15, device=dev)
    is_iterative = check_model_contract(model, sample_x, steps=2)

    selected_tau = float(ckpt.get("selected_threshold", 0.5))
    if thresholds is None:
        eval_policies: list[tuple[str, float]] = [("calibrated", selected_tau), ("fixed_0.5", 0.5)]
    else:
        eval_policies = [(f"tau_{float(t):.1f}", float(t)) for t in thresholds]

    root = Path(dataset_root)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    active_budgets = [int(b) for b in budgets] if is_iterative else []
    contrast_budgets: list[int | str] = list(active_budgets) if is_iterative else ["fixed"]
    max_budget = max(active_budgets) if is_iterative else 1

    # Load splits once, verify dataset_id against checkpoint, and cache forward logits.
    ckpt_dataset_id = ckpt.get("dataset_id")
    dataset_id_verified: str | None = None
    cached_splits: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]] = {}
    grid_sizes_seen: set[int] = set()

    for split_name in splits:
        ds = MazeDataset(root, split=split_name, per_cell_limit=per_cell_limit)
        if ckpt_dataset_id is not None and ds.dataset_id is not None and ckpt_dataset_id != ds.dataset_id:
            raise ValueError(
                f"Dataset ID mismatch for split '{split_name}': checkpoint trained on "
                f"{ckpt_dataset_id}, but {root} has {ds.dataset_id}"
            )
        dataset_id_verified = ds.dataset_id
        grid_sizes_seen.add(int(ds[0][0].shape[-1]))
        cached_splits[split_name] = _run_split_forward(
            model=model,
            dataset=ds,
            device=dev,
            is_iterative=is_iterative,
            max_budget=max_budget,
            batch_size=batch_size,
        )

    results_by_policy: dict[str, dict] = {}
    results_by_threshold: dict[str, dict] = {}
    all_csv_rows: list[dict] = []

    for policy_name, tau in eval_policies:
        split_reports: dict[str, dict] = {}
        all_example_rows: list[dict] = []
        by_key: dict[tuple[str, str], dict] = {}

        for split_name in splits:
            x_cat, y_cat, out_cat, meta_rows = cached_splits[split_name]
            split_report, example_rows, csv_rows = _evaluate_cached_split(
                x_cat=x_cat,
                y_cat=y_cat,
                out_cat=out_cat,
                meta_rows=meta_rows,
                split_name=split_name,
                is_iterative=is_iterative,
                budgets=active_budgets,
                train_iterations=train_iterations,
                prob_threshold=tau,
                threshold_policy=policy_name,
                run_id=run_id,
                model_name=model_name,
                seed=seed,
            )
            if compare_confidence and is_iterative and train_iterations in active_budgets:
                # Keep the primary strict scores and latency measurements on raw outputs.
                split_report["readout_comparison"] = compare_readouts(
                    out_cat, y_cat, train_iterations, prob_to_logit(tau), active_budgets
                )
            split_reports[split_name] = split_report
            all_example_rows.extend(example_rows)
            all_csv_rows.extend(csv_rows)
            for row in example_rows:
                by_key[(row["split"], row["id"])] = row

        matched = evaluate_matched_contrasts(
            by_key, root / "matched_comparisons.csv", budgets=contrast_budgets
        )
        overall_strategy = compute_strategy_correlations(all_example_rows) if is_iterative else None

        policy_entry = {
            "threshold_policy": policy_name,
            "probability_threshold": tau,
            "is_selected_threshold": policy_name == "calibrated" or abs(tau - selected_tau) < 1e-9,
            "splits": split_reports,
            "matched_contrasts": matched,
            "overall_strategy_correlations": overall_strategy,
        }
        results_by_policy[policy_name] = policy_entry
        results_by_threshold[f"{tau:.1f}"] = policy_entry

    _write_per_example_csv(out_path / "per_example_predictions.csv", all_csv_rows)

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
        "run_id": run_id,
        "checkpoint": str(ckpt_file),
        "checkpoint_git_commit": ckpt.get("git_commit"),
        "dataset_id": dataset_id_verified or ckpt_dataset_id,
        "model_name": model_name,
        "supervision": config.get("training", {}).get("supervision", "final"),
        "seed": seed,
        "params": count_parameters(model),
        "is_iterative": is_iterative,
        "train_iterations": train_iterations,
        "selected_threshold": selected_tau,
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
        "evaluated_budgets": active_budgets if is_iterative else ["fixed"],
        "results_by_policy": results_by_policy,
        "results_by_threshold": results_by_threshold,
        "latency_benchmarks": latency_records,
    }
    (out_path / "sweep_summary.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    return full_report


def _write_per_example_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    fieldnames = [
        "run_id",
        "model_name",
        "seed",
        "split",
        "maze_id",
        "size",
        "difficulty_cell",
        *STRATEGY_DESCRIPTORS,
        "steps",
        "threshold_policy",
        "probability_threshold",
        "solved",
        "optimal",
        "iou",
        "failure_reason",
        "failure_flags",
        "first_exact_success",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
