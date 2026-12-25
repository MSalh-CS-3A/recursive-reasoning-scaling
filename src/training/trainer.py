"""Shared training harness for M0/M1/M2 maze models (issue #4).

Implements the training, checkpointing, threshold calibration and run-metadata
logging contract specified in docs/EXPERIMENTS.md and docs/LOSS_AND_EVALUATION.md.
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import evaluate_batch, summarize_records
from src.models.baseline import count_parameters, estimate_conv_macs
from src.training.losses import build_loss, compute_free_pos_weight, compute_step_loss


DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def prob_to_logit(prob: float) -> float:
    """Convert probability threshold tau in (0, 1) to logit threshold."""
    if not 0.0 < prob < 1.0:
        raise ValueError(f"Probability threshold must be in (0, 1), got {prob}")
    if prob == 0.5:
        return 0.0
    return math.log(prob / (1.0 - prob))


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


def seed_model_init(seed: int) -> None:
    """Seed PyTorch and NumPy RNGs for model initialization."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_commit_sha() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _extract_final_logits(outputs: torch.Tensor) -> torch.Tensor:
    if outputs.ndim == 4:
        return outputs
    if outputs.ndim == 5:
        return outputs[:, -1]
    raise ValueError(f"Unexpected model output shape: {tuple(outputs.shape)}")


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
    """Run inference over a DataLoader and return stacked (x, y, final_logits, mean_loss)."""
    model.eval()
    xs, ys, logits_list = [], [], []
    losses = []
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        outputs = model(x)
        if loss_fn is not None:
            losses.append(float(compute_step_loss(loss_fn, outputs, x, y).item()))
        xs.append(x.cpu())
        ys.append(y.cpu())
        logits_list.append(_extract_final_logits(outputs).cpu())

    mean_loss = float(np.mean(losses)) if losses else None
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(logits_list, dim=0), mean_loss


def evaluate_predictions(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    logits_all: torch.Tensor,
    prob_threshold: float = 0.5,
) -> dict:
    """Evaluate stacked predictions at a probability threshold tau."""
    summary, _ = evaluate_batch(
        x_all,
        y_all,
        logits_all,
        logit_threshold=prob_to_logit(prob_threshold),
    )
    summary["probability_threshold"] = float(prob_threshold)
    return summary


def calibrate_threshold(
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    logits_val: torch.Tensor,
    grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
) -> tuple[float, dict, list[dict]]:
    """Select tau on validation per docs/LOSS_AND_EVALUATION.md §3.

    Maximize strict_solve_rate, break ties with mean_iou, then proximity to 0.5,
    then smaller tau if an exact tie persists.
    """
    candidates = []
    for tau in grid:
        summary = evaluate_predictions(x_val, y_val, logits_val, prob_threshold=float(tau))
        candidates.append(summary)

    def sort_key(item: dict) -> tuple[float, float, float, float]:
        tau = item["probability_threshold"]
        return (
            round(float(item["strict_solve_rate"]), 12),
            round(float(item["mean_iou"]), 12),
            round(-abs(tau - 0.5), 12),
            -tau,
        )

    best = max(candidates, key=sort_key)
    return float(best["probability_threshold"]), best, candidates


def _is_better_checkpoint(candidate: dict, best: dict | None) -> bool:
    if best is None:
        return True
    cand_key = (
        round(float(candidate["strict_solve_rate"]), 12),
        round(float(candidate["mean_iou"]), 12),
        -float(candidate["val_loss"]),
    )
    best_key = (
        round(float(best["strict_solve_rate"]), 12),
        round(float(best["mean_iou"]), 12),
        -float(best["val_loss"]),
    )
    return cand_key > best_key


def train_model(
    model: nn.Module,
    train_dataset,
    val_dataset,
    config: dict,
    output_dir: Path | str,
    run_id: str | None = None,
) -> dict:
    """Train a maze model with validation checkpointing, resume and full run logging."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    compute_cfg = config.get("compute", {})
    train_cfg = config.get("training", {})
    loss_cfg = config.get("loss", {})
    eval_cfg = config.get("evaluation", {})

    device = resolve_device(str(compute_cfg.get("device", "auto")))
    checkpoint_resume = bool(compute_cfg.get("checkpoint_resume", True))
    batch_size = int(train_cfg.get("batch_size", 64))
    max_epochs = int(train_cfg.get("max_epochs", 50))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    fixed_tau = float(eval_cfg.get("probability_threshold", 0.5))

    # Separate RNG for minibatch ordering per docs/DATASET_PROTOCOL_V2.md §5.
    loader_generator = torch.Generator().manual_seed(seed + 1000)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    train_eval_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Compute class balance strictly from the actual training subset.
    class_balance = compute_free_pos_weight(train_dataset)
    loss_fn = build_loss(loss_cfg, pos_weight=float(class_balance["pos_weight"]))

    model = model.to(device)
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    last_ckpt_path = output_path / "last.pt"
    best_ckpt_path = output_path / "best.pt"

    start_epoch = 1
    optimizer_steps = 0
    best_val_summary: dict | None = None
    best_epoch = 0
    history: list[dict] = []
    elapsed_prior = 0.0

    if checkpoint_resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        optimizer_steps = int(ckpt["optimizer_steps"])
        best_val_summary = ckpt["best_val_summary"]
        best_epoch = int(ckpt["best_epoch"])
        history = list(ckpt["history"])
        elapsed_prior = float(ckpt.get("elapsed_seconds", 0.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = perf_counter()
    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            x, y = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            loss = compute_step_loss(loss_fn, outputs, x, y)
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            epoch_losses.append(float(loss.item()))

        train_loss = float(np.mean(epoch_losses))

        x_val, y_val, logits_val, val_loss = predict_loader(model, val_loader, device, loss_fn=loss_fn)
        val_summary = evaluate_predictions(x_val, y_val, logits_val, prob_threshold=fixed_tau)
        val_summary["val_loss"] = float(val_loss) if val_loss is not None else float("nan")

        epoch_record = {
            "epoch": epoch,
            "optimizer_steps": optimizer_steps,
            "train_loss": train_loss,
            "val_loss": val_summary["val_loss"],
            "val_strict_solve_rate": val_summary["strict_solve_rate"],
            "val_optimal_solve_rate": val_summary["optimal_solve_rate"],
            "val_mean_iou": val_summary["mean_iou"],
            "val_wall_violation_rate": val_summary["wall_violation_rate"],
        }
        history.append(epoch_record)

        if _is_better_checkpoint(val_summary, best_val_summary):
            best_val_summary = val_summary
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "optimizer_steps": optimizer_steps,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "class_balance": class_balance,
                    "val_summary_at_0_5": val_summary,
                },
                best_ckpt_path,
            )

        _sync(device)
        elapsed_total = elapsed_prior + (perf_counter() - t0)
        torch.save(
            {
                "epoch": epoch,
                "optimizer_steps": optimizer_steps,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_summary": best_val_summary,
                "best_epoch": best_epoch,
                "history": history,
                "elapsed_seconds": elapsed_total,
                "config": config,
                "class_balance": class_balance,
            },
            last_ckpt_path,
        )

    _sync(device)
    total_training_seconds = round(elapsed_prior + (perf_counter() - t0), 3)
    peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else None
    )

    # Reload best checkpoint for final validation calibration and train sanity metrics.
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    x_val, y_val, logits_val, best_val_loss = predict_loader(model, val_loader, device, loss_fn=loss_fn)
    val_at_fixed = evaluate_predictions(x_val, y_val, logits_val, prob_threshold=fixed_tau)
    val_at_fixed["val_loss"] = best_val_loss
    selected_tau, val_at_selected, threshold_sweep = calibrate_threshold(x_val, y_val, logits_val)

    x_tr, y_tr, logits_tr, train_eval_loss = predict_loader(model, train_eval_loader, device, loss_fn=loss_fn)
    train_at_fixed = evaluate_predictions(x_tr, y_tr, logits_tr, prob_threshold=fixed_tau)
    train_at_fixed["train_loss"] = train_eval_loss
    train_at_selected = evaluate_predictions(x_tr, y_tr, logits_tr, prob_threshold=selected_tau)

    sample_x = train_dataset[0][0]
    input_shape = (1, int(sample_x.shape[0]), int(sample_x.shape[1]), int(sample_x.shape[2]))
    params = count_parameters(model)
    estimated_macs = estimate_conv_macs(model, input_shape=input_shape)

    dataset_id = getattr(train_dataset, "dataset_id", None)
    now_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metadata = {
        "run_id": run_id or f"{config.get('model', {}).get('name', 'model')}-seed{seed}-{now_tag}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit_sha(),
        "dataset_id": dataset_id,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "seed": seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "config": config,
        "class_balance": class_balance,
        "model_stats": {
            "params": params,
            "estimated_conv_macs_per_sample": estimated_macs,
            "mac_input_shape": list(input_shape),
        },
        "training_stats": {
            "epochs_completed": len(history),
            "optimizer_steps": optimizer_steps,
            "training_seconds": total_training_seconds,
            "peak_gpu_memory_mb": peak_gpu_mb,
            "best_epoch": best_epoch,
        },
        "evaluation": {
            "fixed_threshold": fixed_tau,
            "selected_threshold": selected_tau,
            "val_at_fixed_threshold": val_at_fixed,
            "val_at_selected_threshold": val_at_selected,
            "train_at_fixed_threshold": train_at_fixed,
            "train_at_selected_threshold": train_at_selected,
            "threshold_sweep": threshold_sweep,
        },
    }

    # Update best checkpoint with calibrated threshold for downstream test evaluation.
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        best_ckpt["selected_threshold"] = selected_tau
        best_ckpt["dataset_id"] = dataset_id
        torch.save(best_ckpt, best_ckpt_path)

    (output_path / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (output_path / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
