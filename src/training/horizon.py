"""Phase 2 of issue #20 trials: continue a trained recurrent CNN from states beyond eight steps.

Half of the batches start from the initial state. The others first run n steps without gradient,
with n drawn uniformly in [1, limit]. Eight supervised steps with gradient follow in both cases.
The limit grows linearly up to `horizon` over `ramp_epochs`. A zero horizon is the control: same
updates, batch order, learning-rate schedule and checkpoint rule, without the detached prefix.
This follows the detached prefix of Bansal et al. (2022) but supervises the mean over the suffix.
"""

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from src.data.dataset import MazeDataset
from src.models.baseline import build_model
from src.models.memory import MemoryCNN
from src.models.recurrent import RecurrentMazeCNN
from src.revision import git_commit_sha
from src.training.losses import build_loss, compute_free_pos_weight, compute_step_loss
from src.training.trainer import (
    calibrate_threshold,
    epoch_permutation,
    ids_sha256,
    run_training_from_config,
    sample_ids,
    seed_model_init,
    state_dict_sha256,
)

WINDOW = 8
SELECTION_STEPS = (8, 16, 32)
PHASE1_CONFIGS = {"m2": "configs/exp_m2.yaml", "m3_ungated": "configs/exp_m3_ungated.yaml"}


def initial_state(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """State before the first iteration."""
    h = model.stem(x)
    if isinstance(model, MemoryCNN):
        return h, torch.zeros_like(h[:, :1])
    if isinstance(model, RecurrentMazeCNN):
        return (h,)
    raise TypeError(f"No resumable state for {type(model).__name__}")


def advance(model: nn.Module, x: torch.Tensor, state: tuple[torch.Tensor, ...]):
    """Apply one iteration and return (new state, logits [B, 1, H, W])."""
    if isinstance(model, MemoryCNN):
        state = model.step(x, *state)
        return state, state[1]
    h = model.block(state[0], x)
    return (h,), model.head(h)


def draw_prefix(generator: torch.Generator, limit: int) -> int:
    """Return 0 with probability one half, else a uniform integer in [1, limit]."""
    if limit < 1 or torch.rand((), generator=generator).item() < 0.5:
        return 0
    return int(torch.randint(1, limit + 1, (), generator=generator))


def window_logits(model: nn.Module, x: torch.Tensor, prefix: int, window: int = WINDOW) -> torch.Tensor:
    """Run `prefix` detached steps then `window` steps with gradient. Return [B, window, 1, H, W]."""
    with torch.no_grad() if prefix else torch.enable_grad():
        state = initial_state(model, x)
        for _ in range(prefix):
            state, _ = advance(model, x, state)
    outputs = []
    for _ in range(window):
        state, logits = advance(model, x, state)
        outputs.append(logits)
    return torch.stack(outputs, dim=1)


@torch.no_grad()
def logits_at(model: nn.Module, x: torch.Tensor, steps: Sequence[int], batch: int = 256) -> dict[int, torch.Tensor]:
    """Logits [N, 1, H, W] on CPU after each requested number of iterations."""
    model.eval()
    kept = {t: [] for t in steps}
    for part in x.split(batch):
        state = initial_state(model, part)
        for t in range(1, max(steps) + 1):
            state, logits = advance(model, part, state)
            if t in kept:
                kept[t].append(logits.cpu())
    return {t: torch.cat(v) for t, v in kept.items()}


def exact_and_iou(logits: torch.Tensor, y: torch.Tensor, threshold: float = 0.0) -> tuple[float, float]:
    """Exact-mask rate (equal to strict solve on Wilson trees) and mean IoU."""
    pred, target = (logits >= threshold).flatten(1), y.bool().flatten(1)
    union = (pred | target).sum(1).clamp_min(1)
    return (pred == target).all(1).float().mean().item(), ((pred & target).sum(1) / union).mean().item()


def load_split(root: Path, split: str, per_cell_limit: int | None = None):
    """Return (dataset, x, y) with the whole split stacked in memory."""
    data = MazeDataset(root, split, per_cell_limit)
    items = [data[i][:2] for i in range(len(data))]
    return data, torch.stack([x for x, _ in items]), torch.stack([y for _, y in items])


def check_device(device: str) -> torch.device:
    """Run one convolution now so an unusable GPU fails before training."""
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No GPU. Choose a T4 in the runtime (Colab) or accelerator (Kaggle) settings.")
    try:
        nn.Conv2d(3, 4, 3).to(target)(torch.zeros(1, 3, 8, 8, device=target)).sum().item()
    except RuntimeError as exc:
        raise RuntimeError("This GPU does not work with the installed PyTorch. Choose a T4.") from exc
    return target


def train_horizon(
    phase1: Path, output: Path, data_root: Path, *, horizon: int, epochs: int = 50, ramp_epochs: int = 20,
    learning_rate: float = 1e-3, clip_norm: float = 1.0, device: str = "cpu",
    train_per_cell: int | None = None, val_per_cell: int | None = None,
    on_epoch_end: Callable[[list[dict], int], None] | None = None,
) -> Path:
    """Continue the checkpoint `phase1` and write best.pt, history.json and run_metadata.json.

    A finished run with the same settings is reused. An interrupted run restarts from phase 1.
    """
    if type(horizon) is not int or horizon < 0 or epochs < 1 or ramp_epochs < 1:
        raise ValueError("horizon must be a nonnegative integer; epochs and ramp_epochs must be positive")
    target = check_device(device)
    ckpt = torch.load(phase1, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    seed = int(config["seed"])
    if config["model"]["train_iterations"] != WINDOW or config["training"]["supervision"] != "mean":
        raise ValueError("Phase 1 must use eight steps with mean supervision")
    model = build_model(config["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    settings = {
        "model": config["model"]["name"], "seed": seed, "horizon": horizon, "window": WINDOW, "epochs": epochs,
        "ramp_epochs": ramp_epochs, "learning_rate": learning_rate, "clip_norm": clip_norm,
        "weight_decay": config["training"]["weight_decay"], "batch_size": config["training"]["batch_size"],
        "train_per_cell": train_per_cell, "val_per_cell": val_per_cell, "dataset_id": ckpt["dataset_id"],
        "phase1_sha256": state_dict_sha256(model), "phase1_epoch": ckpt["epoch"],
        "selection": f"mean exact rate at {list(SELECTION_STEPS)} steps, then IoU at 8", "commit": git_commit_sha(),
    }
    meta_path = output / "run_metadata.json"
    if meta_path.is_file():
        if json.loads(meta_path.read_text())["settings"] != settings:
            raise ValueError(f"{output} holds a run with other settings. Use a new output folder.")
        print(f"Reusing finished run {output}")
        return output

    train_data, x_train, y_train = load_split(data_root, "train", train_per_cell)
    val_data, x_val, y_val = load_split(data_root, "validation", val_per_cell)
    if train_data.dataset_id != ckpt["dataset_id"]:
        raise ValueError("Phase 1 was trained on another dataset")
    loss_fn = build_loss(config["loss"], pos_weight=compute_free_pos_weight(train_data)["pos_weight"])
    model.to(target)
    x_train, y_train, x_val_device = x_train.to(target), y_train.to(target), x_val.to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=settings["weight_decay"])
    batch = settings["batch_size"]
    updates = epochs * math.ceil(len(x_train) / batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=learning_rate * 0.01)
    output.mkdir(parents=True, exist_ok=True)
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)
    history, best, start = [], None, perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed * 100_003 + epoch)
        limit = min(horizon, math.ceil(horizon * epoch / ramp_epochs))
        # Continue the phase 1 sequence of batch orders, identical for every arm.
        order = torch.tensor(epoch_permutation(len(x_train), seed, 1000 + epoch), device=target)
        total, norms = 0.0, []
        for index in order.split(batch):
            x, y = x_train[index], y_train[index]
            loss = compute_step_loss(loss_fn, window_logits(model, x, draw_prefix(generator, limit)), x, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            norms.append(nn.utils.clip_grad_norm_(model.parameters(), clip_norm))
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        scores = {t: exact_and_iou(z, y_val) for t, z in logits_at(model, x_val_device, SELECTION_STEPS).items()}
        record = {
            "epoch": epoch, "prefix_limit": limit, "train_loss": total / len(x_train),
            "median_grad_norm": torch.stack(norms).median().item(),
            **{f"val_exact_{t}": s[0] for t, s in scores.items()}, "val_iou_8": scores[8][1],
            "elapsed_seconds": round(perf_counter() - start, 1),
        }
        history.append(record)
        key = (round(sum(s[0] for s in scores.values()), 9), round(scores[8][1], 9))
        if best is None or key > best[0]:
            best = (key, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        (output / "history.json").write_text(json.dumps(history, indent=1))
        left = (perf_counter() - start) / epoch * (epochs - epoch)
        print(f"{settings['model']} h={horizon} | epoch {epoch}/{epochs} | prefix <= {limit} | loss {record['train_loss']:.4f}"
              f" | val T8 {scores[8][0]:.3f} T16 {scores[16][0]:.3f} T32 {scores[32][0]:.3f}"
              f" | best {best[1]} | left {left / 60:.1f} min", flush=True)
        if on_epoch_end is not None:
            on_epoch_end(history, epochs)
    model.load_state_dict(best[2])
    threshold = calibrate_threshold(x_val, y_val, logits_at(model, x_val_device, (8,))[8])[0]
    torch.save({"model_state_dict": best[2], "config": config, "epoch": best[1], "selected_threshold": threshold,
                "dataset_id": ckpt["dataset_id"], "phase2": settings}, output / "best.pt")
    meta_path.write_text(json.dumps({
        "settings": settings, "best_epoch": best[1], "selected_threshold": threshold,
        "train_ids_sha256": ids_sha256(sample_ids(train_data)), "val_ids_sha256": ids_sha256(sample_ids(val_data)),
        "training_seconds": round(perf_counter() - start, 1), "torch": torch.__version__,
        "peak_memory_mb": round(torch.cuda.max_memory_allocated(target) / 1e6) if target.type == "cuda" else None,
        "device": torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu",
    }, indent=1))
    return output


def run_phase2(
    models: Sequence[str], horizons: Sequence[int], seeds: Sequence[int], *, phase1_root: Path, runs_root: Path,
    data_root: Path, source_root: Path, device: str, smoke: bool = False,
) -> list[dict]:
    """Train every (model, horizon, seed). Train phase 1 first for a seed without a checkpoint."""
    if not set(models) <= PHASE1_CONFIGS.keys() or 0 not in horizons:
        raise ValueError(f"Choose models from {sorted(PHASE1_CONFIGS)} and keep the control horizon 0")
    check_device(device)
    limits = {"train_per_cell": 8, "val_per_cell": 2, "epochs": 2, "ramp_epochs": 1} if smoke else {}
    entries = []
    for seed in seeds:
        for name in models:
            phase1 = phase1_root / name / str(seed) / "best.pt"
            if not phase1.is_file():
                folder = runs_root / "phase1" / name / str(seed)
                print(f"Phase 1 for {name}, seed {seed}")
                seed_model_init(seed)
                run_training_from_config(
                    source_root / PHASE1_CONFIGS[name], folder, dataset_root=data_root, seed=seed, device=device,
                    max_epochs=1 if smoke else None, train_per_cell_limit=8 if smoke else None,
                    val_per_cell_limit=2 if smoke else None,
                )
                phase1 = folder / "best.pt"
            entries.append({"model": name, "seed": seed, "arm": "phase 1", "checkpoint": phase1})
            for horizon in horizons:
                folder = runs_root / "phase2" / name / f"h{horizon:02d}" / str(seed)
                train_horizon(phase1, folder, data_root, horizon=horizon, device=device, **limits)
                arm = "control (8 steps)" if horizon == 0 else f"horizon {horizon}"
                entries.append({"model": name, "seed": seed, "arm": arm, "checkpoint": folder / "best.pt"})
    return entries
