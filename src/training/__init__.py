"""Training objectives, shared training harness and M1/M2 supervision ablation."""

from src.training.ablation import (
    check_supervision_pair,
    compare_supervision_runs,
    run_supervision_ablation,
    run_supervision_ablation_from_config,
    verify_initial_parity,
)
from src.training.losses import (
    PlainBCELoss,
    WeightedFreeWallBCELoss,
    WeightedFreeWallDiceBCELoss,
    build_loss,
    compute_free_pos_weight,
    compute_step_loss,
)
from src.training.trainer import (
    DEFAULT_THRESHOLD_GRID,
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
    "PlainBCELoss",
    "WeightedFreeWallBCELoss",
    "WeightedFreeWallDiceBCELoss",
    "build_loss",
    "calibrate_threshold",
    "compute_free_pos_weight",
    "compute_step_loss",
    "evaluate_predictions",
    "is_better_checkpoint",
    "predict_loader",
    "prob_to_logit",
    "resolve_device",
    # M1/M2 supervision comparison (issue #6).
    "check_supervision_pair",
    "compare_supervision_runs",
    "run_supervision_ablation",
    "run_supervision_ablation_from_config",
    "run_training_from_config",
    "seed_model_init",
    "train_model",
    "verify_initial_parity",
]
