"""Batch and multi-iteration maze evaluation metrics (issue #3).

Computes exact match, IoU, strict solve rate, optimal solve rate, length ratio
among valid paths, permissive connectivity, independent failure-flag counts, and
per-iteration dynamics (first success and overthinking measured as the share of
examples solved at one budget that are lost at a later one).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from src.evaluation.validator import extract_endpoints, validate_predicted_mask


def prob_to_logit(prob: float) -> float:
    """Convert probability threshold tau in (0, 1) to logit threshold."""
    if not 0.0 < prob < 1.0:
        raise ValueError(f"Probability threshold must be in (0, 1), got {prob}")
    if prob == 0.5:
        return 0.0
    return math.log(prob / (1.0 - prob))


def _to_numpy(tensor_or_array) -> np.ndarray:
    if hasattr(tensor_or_array, "detach"):
        return tensor_or_array.detach().cpu().numpy()
    return np.asarray(tensor_or_array)


def binarize_logits(logits, logit_threshold: float = 0.0) -> np.ndarray:
    """Select pixels with logit >= logit_threshold.

    This is the selection rule sigmoid(logit) >= tau with logit_threshold = log(tau / (1 - tau)),
    so the default 0.0 corresponds to tau = 0.5 and a pixel predicted at exactly p = 0.5 is selected.
    """
    return _to_numpy(logits) >= logit_threshold


def compute_pixel_metrics(pred_mask: np.ndarray, target_mask: np.ndarray) -> dict[str, float | bool]:
    """Compute exact match, IoU, precision, recall and F1 on binary masks."""
    pred = np.asarray(pred_mask, dtype=bool).squeeze()
    target = np.asarray(target_mask, dtype=bool).squeeze()
    if pred.shape != target.shape:
        raise ValueError(f"Mask shape mismatch: pred {pred.shape} vs target {target.shape}")

    exact_match = bool(np.array_equal(pred, target))
    intersection = int((pred & target).sum())
    union = int((pred | target).sum())
    pred_sum = int(pred.sum())
    target_sum = int(target.sum())

    iou = 1.0 if union == 0 else intersection / union
    precision = 1.0 if (pred_sum == 0 and target_sum == 0) else (intersection / pred_sum if pred_sum > 0 else 0.0)
    recall = 1.0 if (pred_sum == 0 and target_sum == 0) else (intersection / target_sum if target_sum > 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "exact_match": exact_match,
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def evaluate_sample(
    x_sample,
    y_sample,
    logits_sample,
    logit_threshold: float = 0.0,
    optimal_length: int | None = None,
) -> dict:
    """Evaluate a single maze prediction (strict + pixel metrics, no BFS repair)."""
    x_np = _to_numpy(x_sample)
    y_np = _to_numpy(y_sample) > 0.5
    pred_mask = binarize_logits(logits_sample, logit_threshold=logit_threshold)

    walls, start, goal = extract_endpoints(x_np)
    if optimal_length is None:
        target_cells = int(y_np.sum())
        optimal_length = max(0, target_cells - 1)

    validation = validate_predicted_mask(
        walls=walls,
        start=start,
        goal=goal,
        pred_mask=pred_mask,
        optimal_length=optimal_length,
    )
    pixel = compute_pixel_metrics(pred_mask, y_np)

    return {
        "strict_valid": validation.strict_valid,
        "optimal": validation.optimal,
        "permissive_connected": validation.permissive_connected,
        "exact_match": pixel["exact_match"],
        "iou": pixel["iou"],
        "precision": pixel["precision"],
        "recall": pixel["recall"],
        "f1": pixel["f1"],
        "predicted_length": validation.predicted_length,
        "optimal_length": validation.optimal_length,
        "length_ratio": validation.length_ratio,
        "failure_reason": validation.failure_reason,
        "failure_flags": list(validation.failure_flags),
        "num_selected": validation.num_selected,
        "num_wall_violations": validation.num_wall_violations,
        "num_components": validation.num_components,
    }


def summarize_records(records: Sequence[dict]) -> dict:
    """Aggregate per-sample evaluation dictionaries into split-level summary metrics."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot summarize an empty list of evaluation records")

    valid_ratios = [r["length_ratio"] for r in records if r["strict_valid"] and r["length_ratio"] is not None]
    # Flags overlap: each example contributes once to every flag it carries.
    failures = Counter(flag for r in records for flag in r["failure_flags"])
    primary_failures = Counter(r["failure_reason"] for r in records if r["failure_reason"] is not None)

    return {
        "n": n,
        "strict_solve_rate": sum(r["strict_valid"] for r in records) / n,
        "optimal_solve_rate": sum(r["optimal"] for r in records) / n,
        "exact_match_rate": sum(r["exact_match"] for r in records) / n,
        "mean_iou": float(np.mean([r["iou"] for r in records])),
        "permissive_connectivity_rate": sum(r["permissive_connected"] for r in records) / n,
        "valid_count": sum(r["strict_valid"] for r in records),
        "mean_length_ratio": float(np.mean(valid_ratios)) if valid_ratios else None,
        "wall_violation_rate": sum(r["num_wall_violations"] > 0 for r in records) / n,
        "failure_counts": dict(sorted(failures.items())),
        "primary_failure_counts": dict(sorted(primary_failures.items())),
    }


def evaluate_batch(
    x_batch,
    y_batch,
    logits_batch,
    logit_threshold: float = 0.0,
    optimal_lengths: Sequence[int] | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate a batch [B, 3, H, W], [B, 1, H, W], [B, 1, H, W]."""
    x_np = _to_numpy(x_batch)
    y_np = _to_numpy(y_batch)
    logits_np = _to_numpy(logits_batch)

    if x_np.ndim != 4 or x_np.shape[1] != 3:
        raise ValueError(f"Expected x_batch shape (B, 3, H, W), got {x_np.shape}")
    batch_size = x_np.shape[0]
    if y_np.shape[0] != batch_size or logits_np.shape[0] != batch_size:
        raise ValueError("Batch size mismatch between x_batch, y_batch, and logits_batch")
    if optimal_lengths is not None and len(optimal_lengths) != batch_size:
        raise ValueError("Length mismatch between optimal_lengths and batch size")

    records = [
        evaluate_sample(
            x_np[i],
            y_np[i],
            logits_np[i],
            logit_threshold=logit_threshold,
            optimal_length=None if optimal_lengths is None else int(optimal_lengths[i]),
        )
        for i in range(batch_size)
    ]
    return summarize_records(records), records


def _transition_counts(solved_from: np.ndarray, solved_to: np.ndarray) -> dict:
    """Solved/unsolved changes between two budgets, with the conditional regression rate."""
    solved_count = int(solved_from.sum())
    regressed = int((solved_from & ~solved_to).sum())
    recovered = int((~solved_from & solved_to).sum())
    return {
        "solved_at_from": solved_count,
        "correct_to_incorrect": regressed,
        "incorrect_to_correct": recovered,
        # Share of the examples solved at the first budget that are no longer solved at the second.
        "regression_rate": regressed / solved_count if solved_count > 0 else None,
    }


def evaluate_iterations(
    x_batch,
    y_batch,
    step_logits,
    iterations: Sequence[int] | None = None,
    logit_threshold: float = 0.0,
    optimal_lengths: Sequence[int] | None = None,
    train_iterations: int | None = None,
) -> dict:
    """Evaluate per-step recurrent logits [B, T, 1, H, W] on the same examples.

    The per-example solve indicator q_i(t) is the strict-solve flag. Reports per-step
    summaries, the first iteration at which each example is solved (oracle diagnostic),
    and transitions between consecutive budgets.

    Overthinking between budgets t1 < t2 is
    sum_i [q_i(t1)=1 and q_i(t2)=0] / sum_i q_i(t1), reported as ``regression_rate``
    and left as None when nothing is solved at t1; raw counts are always kept so the
    rate can be read together with its denominator. When ``train_iterations`` is given,
    overthinking is also measured from that budget to every larger budget, so that
    solutions found and lost before the training budget are not counted.
    """
    x_np = _to_numpy(x_batch)
    y_np = _to_numpy(y_batch)
    logits_np = _to_numpy(step_logits)

    if logits_np.ndim != 5:
        raise ValueError(f"Expected step_logits shape (B, T, 1, H, W), got {logits_np.shape}")
    batch_size, num_steps = logits_np.shape[0], logits_np.shape[1]
    if num_steps < 1:
        raise ValueError("step_logits must contain at least one iteration")

    iter_labels = list(range(1, num_steps + 1)) if iterations is None else [int(t) for t in iterations]
    if len(iter_labels) != num_steps:
        raise ValueError(f"Expected {num_steps} iteration labels, got {len(iter_labels)}")
    if any(later <= earlier for earlier, later in zip(iter_labels, iter_labels[1:])):
        raise ValueError(f"Iteration labels must be strictly increasing, got {iter_labels}")
    if train_iterations is not None and int(train_iterations) not in iter_labels:
        raise ValueError(f"train_iterations={train_iterations} is not among the evaluated iterations {iter_labels}")

    per_step_summaries = []
    strict_matrix = np.zeros((batch_size, num_steps), dtype=bool)
    optimal_matrix = np.zeros((batch_size, num_steps), dtype=bool)

    for t_idx in range(num_steps):
        summary, records = evaluate_batch(
            x_np,
            y_np,
            logits_np[:, t_idx],
            logit_threshold=logit_threshold,
            optimal_lengths=optimal_lengths,
        )
        summary["iteration"] = iter_labels[t_idx]
        per_step_summaries.append(summary)
        for i, rec in enumerate(records):
            strict_matrix[i, t_idx] = rec["strict_valid"]
            optimal_matrix[i, t_idx] = rec["optimal"]

    first_strict = [
        iter_labels[int(np.argmax(strict_matrix[i]))] if strict_matrix[i].any() else None
        for i in range(batch_size)
    ]
    first_optimal = [
        iter_labels[int(np.argmax(optimal_matrix[i]))] if optimal_matrix[i].any() else None
        for i in range(batch_size)
    ]

    transitions = [
        {
            "from_iteration": iter_labels[t_idx - 1],
            "to_iteration": iter_labels[t_idx],
            **_transition_counts(strict_matrix[:, t_idx - 1], strict_matrix[:, t_idx]),
        }
        for t_idx in range(1, num_steps)
    ]

    report = {
        "n": batch_size,
        "iterations": iter_labels,
        "per_step": per_step_summaries,
        "first_strict_success": first_strict,
        "first_optimal_success": first_optimal,
        "transitions": transitions,
        "total_correct_to_incorrect_transitions": sum(t["correct_to_incorrect"] for t in transitions),
        # Oracle best-over-time rate: diagnostic only, not a deployable stopping rule.
        "ever_strict_rate": float(strict_matrix.any(axis=1).mean()),
        "final_strict_rate": float(strict_matrix[:, -1].mean()),
    }

    if train_iterations is not None:
        train_idx = iter_labels.index(int(train_iterations))
        report["train_iterations"] = int(train_iterations)
        report["overthinking_from_train"] = [
            {
                "from_iteration": iter_labels[train_idx],
                "to_iteration": iter_labels[t_idx],
                **_transition_counts(strict_matrix[:, train_idx], strict_matrix[:, t_idx]),
            }
            for t_idx in range(train_idx + 1, num_steps)
        ]

    return report
