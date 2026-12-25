"""Training objectives and shared training harness."""

from src.training.losses import (
    PlainBCELoss,
    WeightedFreeWallBCELoss,
    WeightedFreeWallDiceBCELoss,
    build_loss,
    compute_free_pos_weight,
    compute_step_loss,
)
from src.training.progress import (
    LiveProgress,
    format_register_row,
    format_run_summary,
    load_run,
    plot_history,
    show_run,
)
from src.training.trainer import (
    DEFAULT_THRESHOLD_GRID,
    EpochCallback,
    calibrate_threshold,
    evaluate_predictions,
    is_better_checkpoint,
    predict_loader,
    prob_to_logit,
    resolve_device,
    run_training_from_config,
    seed_model_init,
    train_model,
)

__all__ = [
    "DEFAULT_THRESHOLD_GRID",
    "EpochCallback",
    "LiveProgress",
    "PlainBCELoss",
    "WeightedFreeWallBCELoss",
    "WeightedFreeWallDiceBCELoss",
    "build_loss",
    "calibrate_threshold",
    "compute_free_pos_weight",
    "compute_step_loss",
    "evaluate_predictions",
    "format_register_row",
    "format_run_summary",
    "is_better_checkpoint",
    "load_run",
    "plot_history",
    "predict_loader",
    "prob_to_logit",
    "resolve_device",
    "run_training_from_config",
    "seed_model_init",
    "show_run",
    "train_model",
]
