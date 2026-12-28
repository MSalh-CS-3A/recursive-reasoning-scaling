"""Train the M4 evaluation head on a frozen recurrent solver.

The solver, its threshold and its trajectories never change. At a few steps of every batch the head
receives a binary target, 1 when the thresholded mask equals the whole path. Training mazes are new
draws from the training difficulty cells, because the solver has already fitted its own training set.
Steps are drawn from 1 to 32, not only after 8: unfinished early answers are the closest examples of the
unfinished answers met at step 8 on longer paths.
A second fresh set selects the head checkpoint and the best fixed step. No test split is used here.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from src.data.fresh import fresh_mazes
from src.evaluation.answer_memory import confidence_score
from src.models.baseline import build_model
from src.models.quality import VARIANTS, QualityHead
from src.revision import git_commit_sha
from src.training.horizon import PHASE1_CONFIGS, advance, check_device, initial_state
from src.training.trainer import epoch_permutation, prob_to_logit, state_dict_sha256


def load_solver(checkpoint: Path, device: str = "cpu") -> tuple[torch.nn.Module, float, dict]:
    """Return (frozen model, logit threshold, checkpoint)."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(ckpt["config"]["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval().requires_grad_(False), prob_to_logit(ckpt["selected_threshold"]), ckpt


def answers(model, x: torch.Tensor, steps: int, logit_threshold: float):
    """Yield (step, state, logits relative to the threshold) without gradient."""
    state = initial_state(model, x)
    for step in range(1, steps + 1):
        with torch.no_grad():
            state, logits = advance(model, x, state)
        yield step, state[0], logits - logit_threshold


def exact(relative_logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """True [B] where the thresholded mask equals the target."""
    return ((relative_logits >= 0) == y.bool()).flatten(1).all(1)


@torch.no_grad()
def score_steps(model, heads: dict[str, QualityHead], x, y, logit_threshold: float, steps: int, batch: int = 100):
    """Return exact outcomes [N, steps] and one score array per readout, in logits for the heads."""
    device = next(model.parameters()).device
    solved, scores = [], {name: [] for name in ("confidence", *heads)}
    for part, target in zip(x.split(batch), y.split(batch), strict=True):
        part, target = part.to(device), target.to(device)
        ok, kept = [], {name: [] for name in scores}
        for _, state, z in answers(model, part, steps, logit_threshold):
            ok.append(exact(z, target))
            kept["confidence"].append(confidence_score(z))
            for name, head in heads.items():
                kept[name].append(head(part, state, z.sigmoid()))
        solved.append(torch.stack(ok, 1).cpu())
        for name, values in kept.items():
            scores[name].append(torch.stack(values, 1).cpu())
    return torch.cat(solved).numpy(), {name: torch.cat(v).numpy() for name, v in scores.items()}


def find_solvers(models: Sequence[str], seeds: Sequence[int], phase1_root: Path, search: Path) -> list[dict]:
    """List the available checkpoints: phase 1, then the finished phase 2 runs found anywhere under `search`."""
    phase2_roots = sorted(p.parent for p in search.rglob("phase2") if p.is_dir()) if search.is_dir() else []
    found = []
    for model in models:
        if model not in PHASE1_CONFIGS:
            raise ValueError(f"Choose models from {sorted(PHASE1_CONFIGS)}")
        for seed in seeds:
            paths = [("phase 1", root / model / str(seed) / "best.pt")
                     for root in (phase1_root, *(r / "phase1" for r in phase2_roots))]
            paths = [item for item in paths if item[1].is_file()][:1]
            for root in phase2_roots:
                for folder in sorted((root / "phase2" / model).glob(f"h*/{seed}")):
                    horizon = int(re.fullmatch(r"h(\d+)", folder.parent.name)[1])
                    if (folder / "run_metadata.json").is_file():
                        paths.append(("control (8 steps)" if horizon == 0 else f"horizon {horizon}", folder / "best.pt"))
            found += [{"model": model, "seed": seed, "arm": arm, "checkpoint": path} for arm, path in dict(paths).items()]
            print(f"{model} seed {seed}: {', '.join(arm for arm, _ in paths) or 'no checkpoint found'}")
    if not found:
        raise FileNotFoundError("No solver checkpoint. Run phase2_horizon.ipynb first or check the paths.")
    return found


def train_quality(
    checkpoint: Path, output: Path, data_root: Path, *, device: str = "cpu", variants: Sequence[str] = tuple(VARIANTS),
    train_per_cell: int = 2000, val_per_cell: int = 500, max_step: int = 32, steps_per_batch: int = 8,
    epochs: int = 15, batch: int = 64, learning_rate: float = 1e-3, weight_decay: float = 1e-4,
) -> Path:
    """Train every head variant on the same batches and steps. Write heads.pt, history.json, run_metadata.json."""
    if not variants or not set(variants) <= VARIANTS.keys():
        raise ValueError(f"Choose variants from {sorted(VARIANTS)}")
    if not 1 <= steps_per_batch <= max_step or epochs < 1:
        raise ValueError("steps_per_batch must lie in [1, max_step] and epochs must be positive")
    check_device(device)
    model, threshold, ckpt = load_solver(checkpoint, device)
    seed = int(ckpt["config"]["seed"])
    before = state_dict_sha256(model)
    settings = {
        "variants": list(variants), "seed": seed, "train_per_cell": train_per_cell, "val_per_cell": val_per_cell,
        "max_step": max_step, "steps_per_batch": steps_per_batch, "epochs": epochs, "batch_size": batch,
        "learning_rate": learning_rate, "weight_decay": weight_decay, "solver_sha256": before,
        "solver_threshold": ckpt["selected_threshold"], "dataset_id": ckpt["dataset_id"],
        "selection": "lowest validation BCE over steps 1 to max_step", "commit": git_commit_sha(),
    }
    meta_path = output / "run_metadata.json"
    if meta_path.is_file():
        if json.loads(meta_path.read_text())["settings"] != settings:
            raise ValueError(f"{output} holds a run with other settings. Use a new output folder.")
        print(f"Reusing finished run {output}")
        return output

    start = perf_counter()
    seen: set[str] = set()
    x, y, train_info = fresh_mazes(data_root, f"m4-train-{seed}", train_per_cell, exclude=seen)
    x_val, y_val, val_info = fresh_mazes(data_root, f"m4-val-{seed}", val_per_cell, exclude=seen)
    print(f"{len(x)} training and {len(x_val)} validation mazes in {perf_counter() - start:.0f} s", flush=True)
    x, y = x.to(device), y.to(device)
    heads, optimizers, schedules = {}, {}, {}
    updates = epochs * -(-len(x) // batch)
    for name in variants:
        torch.manual_seed(seed)
        heads[name] = QualityHead(model.stem.out_channels, *VARIANTS[name]).to(device)
        optimizers[name] = torch.optim.AdamW(heads[name].parameters(), lr=learning_rate, weight_decay=weight_decay)
        schedules[name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers[name], updates, learning_rate * 0.01)
    output.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    history, best = [], {}
    for epoch in range(1, epochs + 1):
        totals = dict.fromkeys(variants, 0.0)
        order = torch.tensor(epoch_permutation(len(x), seed, epoch), device=device)
        for index in order.split(batch):
            chosen = set((torch.randperm(max_step, generator=generator)[:steps_per_batch] + 1).tolist())
            losses = dict.fromkeys(variants, 0.0)
            for step, state, z in answers(model, x[index], max(chosen), threshold):
                if step in chosen:
                    target = exact(z, y[index]).float()
                    for name, head in heads.items():
                        logit = head(x[index], state, z.sigmoid())
                        losses[name] = losses[name] + F.binary_cross_entropy_with_logits(logit, target) / steps_per_batch
            for name, loss in losses.items():
                optimizers[name].zero_grad()
                loss.backward()
                optimizers[name].step()
                schedules[name].step()
                totals[name] += loss.item() * len(index) / len(x)
        solved, scores = score_steps(model, heads, x_val, y_val, threshold, max_step)
        record = {"epoch": epoch, "elapsed_seconds": round(perf_counter() - start, 1)}
        for name, head in heads.items():
            bce = F.binary_cross_entropy_with_logits(torch.from_numpy(scores[name]), torch.from_numpy(solved).float()).item()
            record |= {f"train_bce_{name}": totals[name], f"val_bce_{name}": bce}
            if name not in best or bce < best[name][0]:
                best[name] = (bce, epoch, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        history.append(record)
        (output / "history.json").write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch}/{epochs} | validation BCE | " + " | ".join(
            f"{n} {record[f'val_bce_{n}']:.4f} (best {best[n][1]})" for n in variants), flush=True)
    if state_dict_sha256(model) != before:
        raise RuntimeError("The frozen solver changed")
    rates = solved.mean(0).tolist()  # the solver is frozen, so every epoch gives the same outcomes
    torch.save({"heads": {n: b[2] for n, b in best.items()}, "state_channels": model.stem.out_channels,
                "validation_rate_by_step": rates, "settings": settings}, output / "heads.pt")
    meta_path.write_text(json.dumps({
        "settings": settings, "best_epoch": {n: b[1] for n, b in best.items()}, "train_mazes": train_info,
        "val_mazes": val_info, "validation_rate_by_step": rates,
        "parameters": {n: sum(p.numel() for p in h.parameters()) for n, h in heads.items()},
        "seconds": round(perf_counter() - start, 1), "torch": torch.__version__, "device": device,
    }, indent=1))
    return output


def run_quality(solvers: Sequence[dict], runs_root: Path, data_root: Path, *, device: str, smoke: bool = False) -> list[dict]:
    """Train the heads of every solver. Return the entries with the folder of their heads."""
    limits = {"train_per_cell": 8, "val_per_cell": 4, "epochs": 2} if smoke else {}
    entries = []
    for solver in solvers:
        arm = re.sub(r"\W+", "_", solver["arm"]).strip("_")
        print(f"Evaluation head for {solver['model']} seed {solver['seed']} {solver['arm']}", flush=True)
        folder = runs_root / "m4" / solver["model"] / arm / str(solver["seed"])
        entries.append({**solver, "heads": train_quality(solver["checkpoint"], folder, data_root, device=device, **limits)})
    return entries
