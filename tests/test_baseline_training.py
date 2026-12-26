"""Unit tests for M0 baseline CNN, loss functions and training harness (issues #4, #20)."""

import json
import math

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.data.maze import generate_maze, path_mask, sample_endpoints, solve_bfs
from src.models import (
    FeedforwardMazeCNN,
    build_model,
    check_model_contract,
    count_parameters,
    estimate_conv_macs,
)
from src.training import (
    PlainBCELoss,
    WeightedFreeWallBCELoss,
    WeightedFreeWallDiceBCELoss,
    calibrate_threshold,
    compute_free_pos_weight,
    compute_step_loss,
    is_better_checkpoint,
    seed_model_init,
    train_model,
)


def _synthetic_maze_dataset(n: int = 8, size: int = 15, seed_offset: int = 0) -> TensorDataset:
    xs = np.zeros((n, 3, size, size), dtype=np.float32)
    ys = np.zeros((n, 1, size, size), dtype=np.float32)
    for i in range(n):
        seed = seed_offset + i
        walls = generate_maze(size, "wilson", seed)
        start, goal = sample_endpoints(size, seed + 1000)
        sol = solve_bfs(walls, start, goal)
        xs[i, 0] = walls.astype(np.float32)
        xs[i, 1, start[0], start[1]] = 1.0
        xs[i, 2, goal[0], goal[1]] = 1.0
        ys[i, 0] = path_mask(size, sol.path).astype(np.float32)
    return TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys))


def test_m0_exact_issue20_params_macs_and_contract():
    m0_params = build_model({"name": "m0_params"})
    m0_compute = build_model({"name": "m0_compute"})
    assert isinstance(m0_params, FeedforwardMazeCNN)
    assert isinstance(m0_compute, FeedforwardMazeCNN)
    assert m0_params.num_blocks == 8
    assert m0_compute.num_blocks == 8
    # Exact analytical counts specified in issue #20:
    assert count_parameters(m0_params) == 75_439
    assert count_parameters(m0_compute) == 606_529
    assert estimate_conv_macs(m0_params, (1, 3, 15, 15)) == 16_889_400
    assert estimate_conv_macs(m0_compute, (1, 3, 15, 15)) == 136_224_000

    # Untied weights: block 0 and block 1 must not share tensors.
    p0 = next(iter(m0_compute.blocks[0].parameters()))
    p1 = next(iter(m0_compute.blocks[1].parameters()))
    assert p0.data_ptr() != p1.data_ptr()

    # Fully convolutional: works on 15x15, 21x21 and 31x31 without padding.
    for size in (15, 21, 31):
        sample_x = torch.zeros(2, 3, size, size)
        out = m0_params(sample_x)
        assert out.shape == (2, 1, size, size)
        assert check_model_contract(m0_params, sample_x, steps=4) is False

    assert check_model_contract(m0_compute, torch.zeros(2, 3, 15, 15), steps=4) is False


def test_weighted_free_wall_bce_zero_logits_and_gradient_signs():
    ds = _synthetic_maze_dataset(n=4, size=15, seed_offset=100)
    stats = compute_free_pos_weight(ds)
    assert stats["pos_weight"] > 1.0
    x, y = ds.tensors

    loss_fn = WeightedFreeWallBCELoss(pos_weight=stats["pos_weight"], lambda_wall=0.2)
    z = torch.zeros_like(y, requires_grad=True)
    loss = loss_fn(z, x, y)
    # At zero logits, both normalized BCE terms equal log(2) regardless of pos_weight.
    assert loss.item() == pytest.approx(math.log(2.0), rel=1e-6)

    loss.backward()
    walls = x[:, 0:1] > 0.5
    pos = y > 0.5
    free_neg = (~walls) & (~pos)
    assert (z.grad[pos] < 0).all()
    assert (z.grad[free_neg] > 0).all()
    assert (z.grad[walls] > 0).all()


def test_losses_no_wall_fallback_dice_and_multistep():
    ds = _synthetic_maze_dataset(n=2, size=15, seed_offset=200)
    x, y = ds.tensors
    z = torch.randn_like(y)

    x_no_wall = x.clone()
    x_no_wall[:, 0] = 0.0
    loss_no_wall = WeightedFreeWallBCELoss(pos_weight=5.0, lambda_wall=0.2)(z, x_no_wall, y)
    assert torch.isfinite(loss_no_wall)

    dice_bce = WeightedFreeWallDiceBCELoss(pos_weight=5.0, lambda_wall=0.2, gamma=0.5)
    loss_mix = dice_bce(z, x, y)
    assert torch.isfinite(loss_mix)

    plain = PlainBCELoss()
    step_logits = torch.stack([z, z + 0.5, z - 0.5], dim=1)
    step_loss = compute_step_loss(plain, step_logits, x, y)
    expected = torch.stack([plain(step_logits[:, t], x, y) for t in range(3)]).mean()
    assert step_loss.item() == pytest.approx(expected.item(), rel=1e-6)


def test_calibrate_threshold_and_earliest_epoch_tiebreak():
    ds = _synthetic_maze_dataset(n=2, size=15, seed_offset=300)
    x, y = ds.tensors
    logits = torch.where(y > 0.5, torch.tensor(10.0), torch.tensor(-10.0))
    tau, best, sweep = calibrate_threshold(x, y, logits)
    assert len(sweep) == 9
    assert tau == pytest.approx(0.5)
    assert best["strict_solve_rate"] == pytest.approx(1.0)

    # Exact tie on strict_solve and mean_iou keeps the earlier epoch.
    best_prev = {"strict_solve_rate": 0.5, "mean_iou": 0.8}
    assert is_better_checkpoint({"strict_solve_rate": 0.5, "mean_iou": 0.8}, best_prev) is False
    assert is_better_checkpoint({"strict_solve_rate": 0.5, "mean_iou": 0.81}, best_prev) is True
    assert is_better_checkpoint({"strict_solve_rate": 0.6, "mean_iou": 0.1}, best_prev) is True


def test_training_harness_checkpoint_and_resume(tmp_path):
    train_ds = _synthetic_maze_dataset(n=8, size=15, seed_offset=400)
    val_ds = _synthetic_maze_dataset(n=4, size=15, seed_offset=500)

    config = {
        "seed": 42,
        "model": {"name": "m0_compute", "hidden_channels": 16, "num_blocks": 2, "train_iterations": 2},
        "training": {"optimizer": "adamw", "learning_rate": 0.01, "batch_size": 4, "max_epochs": 3},
        "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
        "compute": {"device": "cpu", "checkpoint_resume": True},
        "evaluation": {"probability_threshold": 0.5},
    }

    seed_model_init(42)
    model = build_model(config["model"])
    run_dir = tmp_path / "m0_run"
    meta1 = train_model(model, train_ds, val_ds, config, run_dir)
    assert meta1["training_stats"]["epochs_completed"] == 3
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "last.ckpt").exists()
    assert (run_dir / "run_metadata.json").exists()
    assert (run_dir / "history.json").exists()

    # Resume for 2 more epochs (total 5) and verify history & optimizer steps continue cleanly.
    config["training"]["max_epochs"] = 5
    seed_model_init(42)
    model_resumed = build_model(config["model"])
    meta2 = train_model(model_resumed, train_ds, val_ds, config, run_dir)
    assert meta2["training_stats"]["epochs_completed"] == 5
    assert meta2["training_stats"]["optimizer_steps"] > meta1["training_stats"]["optimizer_steps"]
    saved_meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert saved_meta["model_stats"]["params"] == count_parameters(model_resumed)
