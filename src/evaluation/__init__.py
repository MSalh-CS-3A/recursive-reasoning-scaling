"""Strict maze path validation and evaluation metrics."""

from src.evaluation.metrics import (
    binarize_logits,
    compute_pixel_metrics,
    evaluate_batch,
    evaluate_iterations,
    evaluate_sample,
    summarize_records,
)
from src.evaluation.validator import (
    FAILURE_PRECEDENCE,
    ValidationResult,
    extract_endpoints,
    validate_predicted_mask,
)

__all__ = [
    "FAILURE_PRECEDENCE",
    "ValidationResult",
    "binarize_logits",
    "compute_pixel_metrics",
    "evaluate_batch",
    "evaluate_iterations",
    "evaluate_sample",
    "extract_endpoints",
    "summarize_records",
    "validate_predicted_mask",
]
