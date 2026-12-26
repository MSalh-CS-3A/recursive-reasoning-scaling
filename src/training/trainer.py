"""Shared training harness for M0/M1/M2 maze models (issues #4, #20).

Implements the training, checkpointing, threshold calibration and run-metadata
logging contract specified in docs/EXPERIMENTS.md, docs/LOSS_AND_EVALUATION.md
and issue #20.

After every epoch the run directory holds `history.json` (one record per epoch)
and `status.json` (current epoch, best epoch, elapsed time and estimated time
left), so a run can be followed or resumed after a lost Colab session.

Each run records the hashes that issue #20 uses to check paired runs: the initial
weights, the ordered train and validation sample IDs and the batch order of every
epoch. Resuming from `last.ckpt` is refused when the commit, the dataset or a
training setting other than `max_epochs` has changed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import MazeDataset
from src.evaluation.metrics import evaluate_batch
from src.models.baseline import build_model, count_parameters, estimate_conv_macs
from src.revision import git_commit_sha
from src.training.losses import build_loss, compute_free_pos_weight, compute_step_loss
from src.training.progress import estimate_remaining_seconds

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

EpochCallback = Callable[[list[dict], int], None]
"""Called after each epoch with the run history so far and the epoch budget `max_epochs`."""


def _write_json(path: Path, payload) -> None:
    """Write JSON through a temporary file so a reader never sees a half-written file."""
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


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
    """Seed Python, NumPy and PyTorch RNGs for model initialization."""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_sha256(model: nn.Module) -> str:
    """SHA-256 of a model's parameters and buffers: names, dtypes, shapes and exact values.

    Two models built from the same seed and architecture, such as M1 and M2, give the same hash.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        values = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{values.dtype}|{tuple(values.shape)}\n".encode("utf-8"))
        digest.update(values.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def sample_ids(dataset) -> list[str]:
    """Sample IDs in dataset order: the manifest `id` of a MazeDataset, else the position."""
    rows = getattr(dataset, "rows", None)
    if rows is not None and len(rows) == len(dataset) and all("id" in row for row in rows):
        return [str(row["id"]) for row in rows]
    return [str(index) for index in range(len(dataset))]


def ids_sha256(ids: Sequence[str]) -> str:
    """SHA-256 of an ordered list of sample IDs (one ID per line)."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def epoch_permutation(num_samples: int, seed: int, epoch: int) -> list[int]:
    """Training order of one epoch: a permutation drawn from a CPU generator seeded with seed + epoch.

    The permutation is drawn explicitly rather than by `DataLoader(shuffle=True)`, whose order also
    depends on how the loader consumes its generator. The same seed and epoch therefore give the
    same order for every model and PyTorch version.
    """
    generator = torch.Generator().manual_seed(int(seed) + int(epoch))
    return torch.randperm(int(num_samples), generator=generator).tolist()


# Settings allowed to differ when a run resumes from `last.ckpt`: where it runs and how long.
_RESUME_FREE_KEYS = frozenset({"compute", "data.dataset_root", "training.max_epochs"})


def _flatten(config: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _resume_settings(config: dict) -> dict[str, object]:
    return {
        key: value
        for key, value in _flatten(copy.deepcopy(config)).items()
        if not any(key == free or key.startswith(f"{free}.") for free in _RESUME_FREE_KEYS)
    }


def check_resume_compatible(ckpt: dict, identity: dict, checkpoint_path: Path | str) -> None:
    """Raise ValueError if `last.ckpt` belongs to a run with another commit, dataset or settings.

    `identity` holds the current `git_commit`, `dataset_id`, `train_ids_sha256`, `val_ids_sha256`
    and `config`. Values missing on either side (older checkpoints, unknown commit) are skipped.
    The device, the dataset location and `max_epochs` may change.
    """
    problems = []
    for key in ("git_commit", "dataset_id", "train_ids_sha256", "val_ids_sha256"):
        saved, current = ckpt.get(key), identity.get(key)
        if saved is not None and current is not None and saved != current:
            problems.append(f"{key} {saved} -> {current}")
    if "config" in ckpt:
        saved_cfg = _resume_settings(ckpt["config"])
        current_cfg = _resume_settings(identity["config"])
        for key in sorted(saved_cfg.keys() | current_cfg.keys()):
            if saved_cfg.get(key) != current_cfg.get(key):
                problems.append(f"{key} {saved_cfg.get(key)!r} -> {current_cfg.get(key)!r}")
    if problems:
        raise ValueError(
            f"Cannot resume {checkpoint_path}: the run was started with different settings "
            f"({'; '.join(problems)}). Start a new attempt in a new run directory instead."
        )


def progressive_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: nn.Module,
    max_steps: int,
    supervision: str,
    generator: torch.Generator,
) -> torch.Tensor:
    """Progressive loss of Bansal et al. (2022), "End-to-end algorithm synthesis with recurrent networks".

    Draw n in [0, max_steps - 1] and k in [1, max_steps - n]. Run n iterations without gradient,
    detach the state, then run k iterations with gradient and apply the loss to their readouts:
    the last one (`final`, M1) or the mean over the k steps (`mean`, M2). The model cannot rely on
    the iteration count, so it is pushed to improve its state from wherever it starts.
    """
    if not hasattr(model, "unroll") or max_steps < 2:
        raise ValueError("The progressive loss needs a recurrent model and train_iterations >= 2")
    n = int(torch.randint(0, max_steps, (1,), generator=generator))
    k = int(torch.randint(1, max_steps - n + 1, (1,), generator=generator))
    with torch.no_grad():
        h = model.initial_state(x)
        for _ in range(n):
            h = model.step(h, x)
    seq, _ = model.unroll(x, h.detach(), k)
    target = seq if supervision == "mean" else seq[:, -1]
    return compute_step_loss(loss_fn, target, x, y)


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
    steps: int | None = None,
    supervision: str = "final",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
    """Run inference over a DataLoader and return stacked (x, y, final_logits, mean_loss)."""
    model.eval()
    xs, ys, logits_list = [], [], []
    losses = []
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        seq = model(x, steps=steps, return_all=True)
        final_logits = _extract_final_logits(seq)
        if loss_fn is not None:
            target_logits = seq if supervision == "mean" else final_logits
            losses.append(float(compute_step_loss(loss_fn, target_logits, x, y).item()))
        xs.append(x.cpu())
        ys.append(y.cpu())
        logits_list.append(final_logits.cpu())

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
    """Select tau on validation per docs/LOSS_AND_EVALUATION.md section 3.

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


def is_better_checkpoint(candidate: dict, best: dict | None) -> bool:
    """Select checkpoint maximizing strict_solve_rate, then mean_iou, then earliest epoch."""
    if best is None:
        return True
    cand_key = (
        round(float(candidate["strict_solve_rate"]), 12),
        round(float(candidate["mean_iou"]), 12),
    )
    best_key = (
        round(float(best["strict_solve_rate"]), 12),
        round(float(best["mean_iou"]), 12),
    )
    return cand_key > best_key


def train_model(
    model: nn.Module,
    train_dataset,
    val_dataset,
    config: dict,
    output_dir: Path | str,
    run_id: str | None = None,
    on_epoch_end: EpochCallback | None = None,
) -> dict:
    """Train a maze model with validation checkpointing, resume and full run logging.

    `on_epoch_end`, if given, is called after each epoch once `last.ckpt`, `history.json`
    and `status.json` are written. It receives the history list (read only) and `max_epochs`.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    compute_cfg = config.get("compute", {})
    model_cfg = config.get("model", {})
    if run_id is None:
        start_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{model_cfg.get('name', 'model')}-seed{seed}-{start_tag}"
    train_cfg = config.get("training", {})
    loss_cfg = config.get("loss", {})
    eval_cfg = config.get("evaluation", {})

    device = resolve_device(str(compute_cfg.get("device", "auto")))
    checkpoint_resume = bool(compute_cfg.get("checkpoint_resume", True))
    batch_size = int(train_cfg.get("batch_size", 64))
    max_epochs = int(train_cfg.get("max_epochs", 50))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    supervision = str(train_cfg.get("supervision", "final")).lower()
    if supervision not in {"final", "mean"}:
        raise ValueError(f"Unsupported supervision mode: {supervision}")
    train_steps = model_cfg.get("train_iterations")
    train_steps = None if train_steps is None else int(train_steps)
    fixed_tau = float(eval_cfg.get("probability_threshold", 0.5))
    # Optional progressive loss (stability trials): loss = (1 - alpha) * standard + alpha * progressive.
    progressive_cfg = train_cfg.get("progressive") or {}
    progressive_alpha = float(progressive_cfg["alpha"]) if "alpha" in progressive_cfg else None
    if progressive_alpha is not None:
        if not 0.0 < progressive_alpha <= 1.0:
            raise ValueError(f"training.progressive.alpha must be in (0, 1], got {progressive_alpha}")
        if not hasattr(model, "unroll") or train_steps is None or train_steps < 2:
            raise ValueError("training.progressive needs a recurrent model and train_iterations >= 2")

    train_eval_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Compute class balance strictly from the actual training subset.
    class_balance = compute_free_pos_weight(train_dataset)
    loss_fn = build_loss(loss_cfg, pos_weight=float(class_balance["pos_weight"]))

    # Identity of the run (issue #20): initial weights, ordered sample IDs, commit and dataset.
    init_state_sha256: str | None = state_dict_sha256(model)
    train_ids = sample_ids(train_dataset)
    git_commit = git_commit_sha()
    dataset_id = getattr(train_dataset, "dataset_id", None)
    identity = {
        "git_commit": git_commit,
        "dataset_id": dataset_id,
        "train_ids_sha256": ids_sha256(train_ids),
        "val_ids_sha256": ids_sha256(sample_ids(val_dataset)),
        "config": config,
    }

    model = model.to(device)
    optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    last_ckpt_path = output_path / "last.ckpt"
    best_ckpt_path = output_path / "best.pt"

    start_epoch = 1
    optimizer_steps = 0
    best_val_summary: dict | None = None
    best_epoch = 0
    history: list[dict] = []
    elapsed_prior = 0.0

    if checkpoint_resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        check_resume_compatible(ckpt, identity, last_ckpt_path)
        # The initial weights are those of the first session; older checkpoints did not store them.
        init_state_sha256 = ckpt.get("init_state_sha256")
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

    def write_status(state: str, **extra) -> None:
        best_record = next((r for r in history if r["epoch"] == best_epoch), None)
        _write_json(
            output_path / "status.json",
            {
                "run_id": run_id,
                "state": state,
                "epoch": history[-1]["epoch"] if history else 0,
                "max_epochs": max_epochs,
                "optimizer_steps": optimizer_steps,
                "elapsed_seconds": history[-1]["elapsed_seconds"] if history else 0.0,
                "eta_seconds": estimate_remaining_seconds(history, max_epochs),
                "best_epoch": best_epoch,
                "best_val_strict_solve_rate": best_record["val_strict_solve_rate"] if best_record else None,
                "device": str(device),
                "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                **extra,
            },
        )

    t0 = perf_counter()
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_t0 = perf_counter()
        # Deterministic per-epoch order (seed + epoch) per issue #20, logged as a hash of the ordered IDs.
        order = epoch_permutation(len(train_dataset), seed, epoch)
        order_sha256 = ids_sha256([train_ids[index] for index in order])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=order)
        # The progressive draws use their own generator, so the batch order stays the same as without them.
        progress_gen = (
            torch.Generator().manual_seed(seed * 100_003 + epoch) if progressive_alpha is not None else None
        )

        model.train()
        epoch_losses = []
        for batch in train_loader:
            x, y = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad(set_to_none=True)
            seq = model(x, steps=train_steps, return_all=True)
            target_logits = seq if supervision == "mean" else seq[:, -1]
            loss = compute_step_loss(loss_fn, target_logits, x, y)
            if progressive_alpha is not None:
                prog = progressive_loss(model, x, y, loss_fn, train_steps, supervision, progress_gen)
                loss = (1.0 - progressive_alpha) * loss + progressive_alpha * prog
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            epoch_losses.append(float(loss.item()))

        train_loss = float(np.mean(epoch_losses))

        x_val, y_val, logits_val, val_loss = predict_loader(
            model,
            val_loader,
            device,
            loss_fn=loss_fn,
            steps=train_steps,
            supervision=supervision,
        )
        val_summary = evaluate_predictions(x_val, y_val, logits_val, prob_threshold=fixed_tau)
        val_summary["val_loss"] = float(val_loss) if val_loss is not None else float("nan")

        if is_better_checkpoint(val_summary, best_val_summary):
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
        epoch_record = {
            "epoch": epoch,
            "optimizer_steps": optimizer_steps,
            "train_loss": train_loss,
            "val_loss": val_summary["val_loss"],
            "val_strict_solve_rate": val_summary["strict_solve_rate"],
            "val_optimal_solve_rate": val_summary["optimal_solve_rate"],
            "val_mean_iou": val_summary["mean_iou"],
            "val_wall_violation_rate": val_summary["wall_violation_rate"],
            "best_epoch": best_epoch,
            # Wall-clock seconds for this epoch (training, validation and best.pt) and for the run.
            "epoch_seconds": round(perf_counter() - epoch_t0, 3),
            "elapsed_seconds": round(elapsed_total, 3),
            "order_sha256": order_sha256,
        }
        history.append(epoch_record)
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
                "class_balance": class_balance,
                "init_state_sha256": init_state_sha256,
                **identity,
            },
            last_ckpt_path,
        )
        _write_json(output_path / "history.json", history)
        write_status("training")
        if on_epoch_end is not None:
            on_epoch_end(history, max_epochs)

    _sync(device)
    total_training_seconds = round(elapsed_prior + (perf_counter() - t0), 3)
    write_status("evaluating")
    peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else None
    )

    # Reload best checkpoint for final validation calibration and train sanity metrics.
    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    x_val, y_val, logits_val, best_val_loss = predict_loader(
        model, val_loader, device, loss_fn=loss_fn, steps=train_steps, supervision=supervision
    )
    val_at_fixed = evaluate_predictions(x_val, y_val, logits_val, prob_threshold=fixed_tau)
    val_at_fixed["val_loss"] = best_val_loss
    selected_tau, val_at_selected, threshold_sweep = calibrate_threshold(x_val, y_val, logits_val)

    x_tr, y_tr, logits_tr, train_eval_loss = predict_loader(
        model, train_eval_loader, device, loss_fn=loss_fn, steps=train_steps, supervision=supervision
    )
    train_at_fixed = evaluate_predictions(x_tr, y_tr, logits_tr, prob_threshold=fixed_tau)
    train_at_fixed["train_loss"] = train_eval_loss
    train_at_selected = evaluate_predictions(x_tr, y_tr, logits_tr, prob_threshold=selected_tau)

    sample_x = train_dataset[0][0]
    input_shape = (1, int(sample_x.shape[0]), int(sample_x.shape[1]), int(sample_x.shape[2]))
    params = count_parameters(model)
    estimated_macs = estimate_conv_macs(model, input_shape=input_shape, steps=train_steps)

    epoch_orders = [record.get("order_sha256") for record in history]
    metadata = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "dataset_id": dataset_id,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "seed": seed,
        # Paired runs (same phase and seed) must agree on these hashes; see issue #20.
        "hashes": {
            "init_state_sha256": init_state_sha256,
            "train_ids_sha256": identity["train_ids_sha256"],
            "val_ids_sha256": identity["val_ids_sha256"],
            # Hash of the per-epoch `order_sha256` values in history.json, in epoch order.
            "epoch_orders_sha256": ids_sha256(epoch_orders) if all(epoch_orders) and epoch_orders else None,
        },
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
            "train_iterations": train_steps,
            "supervision": supervision,
            "progressive_alpha": progressive_alpha,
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

    if best_ckpt_path.exists():
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        best_ckpt["selected_threshold"] = selected_tau
        best_ckpt["dataset_id"] = dataset_id
        best_ckpt["git_commit"] = metadata["git_commit"]
        torch.save(best_ckpt, best_ckpt_path)

    _write_json(output_path / "history.json", history)
    _write_json(output_path / "run_metadata.json", metadata)
    write_status(
        "finished",
        selected_threshold=selected_tau,
        val_strict_solve_rate_at_selected=val_at_selected["strict_solve_rate"],
        val_mean_iou_at_selected=val_at_selected["mean_iou"],
    )
    return metadata


def run_training_from_config(
    config_path: Path | str,
    output_dir: Path | str,
    *,
    seed: int | None = None,
    device: str | None = None,
    max_epochs: int | None = None,
    num_blocks: int | None = None,
    loss_name: str | None = None,
    supervision: str | None = None,
    dataset_root: Path | str | None = None,
    train_per_cell_limit: int | None = None,
    val_per_cell_limit: int | None = None,
    no_resume: bool = False,
    run_id: str | None = None,
    on_epoch_end: EpochCallback | None = None,
) -> dict:
    """Load a YAML config, apply optional overrides, build model/data and train.

    `on_epoch_end` is passed to `train_model`, for example `LiveProgress()` from a notebook.
    """
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if seed is not None:
        config["seed"] = int(seed)
    if device is not None:
        config.setdefault("compute", {})["device"] = device
    if max_epochs is not None:
        config.setdefault("training", {})["max_epochs"] = int(max_epochs)
    if num_blocks is not None:
        config.setdefault("model", {})["num_blocks"] = int(num_blocks)
    if loss_name is not None:
        config.setdefault("loss", {})["name"] = loss_name
    if supervision is not None:
        config.setdefault("training", {})["supervision"] = supervision
    if dataset_root is not None:
        config.setdefault("data", {})["dataset_root"] = str(dataset_root)
    if train_per_cell_limit is not None:
        config.setdefault("data", {})["train_per_cell_limit"] = int(train_per_cell_limit)
    if val_per_cell_limit is not None:
        config.setdefault("data", {})["validation_per_cell_limit"] = int(val_per_cell_limit)
    if no_resume:
        config.setdefault("compute", {})["checkpoint_resume"] = False

    data_cfg = config["data"]
    root = Path(data_cfg["dataset_root"])
    train_ds = MazeDataset(root, split="train", per_cell_limit=data_cfg.get("train_per_cell_limit"))
    val_ds = MazeDataset(root, split="validation", per_cell_limit=data_cfg.get("validation_per_cell_limit"))

    seed_model_init(int(config.get("seed", 42)))
    model = build_model(config["model"])
    return train_model(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        config=config,
        output_dir=output_dir,
        run_id=run_id,
        on_epoch_end=on_epoch_end,
    )
