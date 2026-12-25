"""Strict maze path validation, evaluation metrics and ID/OOD scaling sweeps."""

from src.evaluation.metrics import (
    binarize_logits,
    compute_pixel_metrics,
    evaluate_batch,
    evaluate_iterations,
    evaluate_sample,
    summarize_records,
)
from src.evaluation.sweep import (
    DEFAULT_BUDGETS,
    DEFAULT_TEST_SPLITS,
    benchmark_inference_latency,
    compute_strategy_correlations,
    evaluate_checkpoint_sweep,
    evaluate_matched_contrasts,
    load_frozen_checkpoint,
)
from src.evaluation.validator import (
    FAILURE_PRECEDENCE,
    ValidationResult,
    extract_endpoints,
    validate_predicted_mask,
)

__all__ = [
    "DEFAULT_BUDGETS",
    "DEFAULT_TEST_SPLITS",
    "FAILURE_PRECEDENCE",
    "ValidationResult",
    "benchmark_inference_latency",
    "binarize_logits",
    "compute_pixel_metrics",
    "compute_strategy_correlations",
    "evaluate_batch",
    "evaluate_checkpoint_sweep",
    "evaluate_iterations",
    "evaluate_matched_contrasts",
    "evaluate_sample",
    "extract_endpoints",
    "load_frozen_checkpoint",
    "summarize_records",
    "validate_predicted_mask",
]
