"""Parity and regression tests for RecurrentMazeCNN and M1/M2 intermediate supervision (issues #6, #20)."""

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.data.maze import generate_maze, path_mask, sample_endpoints, solve_bfs
from src.models import (
    RecurrentMazeCNN,
    build_model,
    check_model_contract,
    count_parameters,
    estimate_conv_macs,
)
from src.training import (
    WeightedFreeWallBCELoss,
    compute_step_loss,
    run_supervision_ablation,
    seed_model_init,
    verify_initial_parity,
)


def _tiny_mazes(n: int = 6, size: int = 15, offset: int = 700) -> TensorDataset:
    xs = np.zeros((n, 3, size, size), dtype=np.float32)
    ys = np.zeros((n, 1, size, size), dtype=np.float32)
    for i in range(n):
        seed = offset + i
        walls = generate_maze(size, "wilson", seed)
        start, goal = sample_endpoints(size, seed + 500)
        sol = solve_bfs(walls, start, goal)
        xs[i, 0] = walls.astype(np.float32)
        xs[i, 1, start[0], start[1]] = 1.0
        xs[i, 2, goal[0], goal[1]] = 1.0
        ys[i, 0] = path_mask(size, sol.path).astype(np.float32)
    return TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys))


def test_recurrent_model_exact_issue20_budget_and_64_step_prefix_invariance():
    m1 = build_model({"name": "m1", "hidden_channels": 64, "train_iterations": 8})
    m0_compute = build_model({"name": "m0_compute"})
    assert isinstance(m1, RecurrentMazeCNN)

    # Exact issue #20 parameter & compute parity:
    assert count_parameters(m1) == 77_441
    assert estimate_conv_macs(m1, (1, 3, 15, 15), steps=8) == 136_224_000
    assert estimate_conv_macs(m1, (1, 3, 15, 15), steps=8) == estimate_conv_macs(m0_compute, (1, 3, 15, 15))

    # Works on 15x15, 21x21 and 31x31 and satisfies the shared contract up to 64 steps.
    for size in (15, 21, 31):
        x = torch.randn(2, 3, size, size)
        assert check_model_contract(m1, x, steps=8) is True

    x15 = torch.randn(2, 3, 15, 15)
    assert check_model_contract(m1, x15, steps=64, probe_steps=[1, 2, 4, 8, 16, 32]) is True

    # Invalid step count must raise ValueError.
    with pytest.raises(ValueError, match="steps must be >= 1"):
        m1(x15, steps=0)


def test_m1_and_m2_t1_exact_loss_and_gradient_equality_and_t8_reduction():
    ds = _tiny_mazes(n=4, size=15, offset=800)
    x, y = ds.tensors
    loss_fn = WeightedFreeWallBCELoss(pos_weight=5.45, lambda_wall=0.2)

    seed_model_init(42)
    m1 = build_model({"name": "m1", "hidden_channels": 16, "train_iterations": 8})
    seed_model_init(42)
    m2 = build_model({"name": "m2", "hidden_channels": 16, "train_iterations": 8})
    verify_initial_parity(m1, m2, x)

    # At T=1, final-only and mean supervision must give identical loss and gradients.
    seq1 = m1(x, steps=1, return_all=True)
    seq2 = m2(x, steps=1, return_all=True)
    loss_final_t1 = compute_step_loss(loss_fn, seq1[:, -1], x, y)
    loss_mean_t1 = compute_step_loss(loss_fn, seq2, x, y)
    assert torch.allclose(loss_final_t1, loss_mean_t1, atol=1e-6, rtol=1e-5)

    loss_final_t1.backward()
    loss_mean_t1.backward()
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    # At T=8, mean supervision equals the exact average of per-step losses and differs from final-only.
    m1.zero_grad()
    m2.zero_grad()
    seq_t8_m1 = m1(x, steps=8, return_all=True)
    seq_t8_m2 = m2(x, steps=8, return_all=True)
    loss_final_t8 = compute_step_loss(loss_fn, seq_t8_m1[:, -1], x, y)
    loss_mean_t8 = compute_step_loss(loss_fn, seq_t8_m2, x, y)
    manual_mean = torch.stack([loss_fn(seq_t8_m2[:, t], x, y) for t in range(8)]).mean()
    assert torch.allclose(loss_mean_t8, manual_mean, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(loss_final_t8, loss_mean_t8)

    loss_final_t8.backward()
    loss_mean_t8.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m2.parameters())


def test_run_supervision_ablation_end_to_end(tmp_path):
    train_ds = _tiny_mazes(n=6, size=15, offset=900)
    val_ds = _tiny_mazes(n=4, size=15, offset=950)
    cfg = {
        "seed": 42,
        "model": {"name": "m2", "hidden_channels": 16, "train_iterations": 4},
        "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
        "training": {"optimizer": "adamw", "learning_rate": 0.005, "batch_size": 3, "max_epochs": 2},
        "compute": {"device": "cpu", "checkpoint_resume": False},
        "evaluation": {"probability_threshold": 0.5},
    }
    summary = run_supervision_ablation(cfg, train_ds, val_ds, tmp_path / "ablation", seed=42)
    assert summary["params_equal"] is True
    assert summary["macs_equal"] is True
    assert summary["optimizer_steps_equal"] is True
    assert (tmp_path / "ablation" / "m1-seed42" / "best.pt").exists()
    assert (tmp_path / "ablation" / "m2-seed42" / "best.pt").exists()
    assert (tmp_path / "ablation" / "ablation_summary_seed42.json").exists()


def test_recurrent_model_reuses_one_block_and_one_head_at_every_step():
    from src.models.baseline import ResidualConvBlock

    model = build_model({"name": "m1", "hidden_channels": 16, "train_iterations": 8})
    assert sum(isinstance(m, ResidualConvBlock) for m in model.modules()) == 1
    assert sum(isinstance(m, torch.nn.Conv2d) for m in model.modules()) == 4  # stem, 2 block convs, head
    # The parameter count does not depend on the number of steps.
    assert count_parameters(model) == count_parameters(
        build_model({"name": "m1", "hidden_channels": 16, "train_iterations": 32})
    )

    calls = {"block": 0, "head": 0}
    hooks = [
        model.block.register_forward_hook(lambda *_: calls.__setitem__("block", calls["block"] + 1)),
        model.head.register_forward_hook(lambda *_: calls.__setitem__("head", calls["head"] + 1)),
    ]
    x = torch.randn(2, 3, 15, 15)
    seq = model(x, steps=5, return_all=True)
    assert calls == {"block": 5, "head": 5}
    for hook in hooks:
        hook.remove()

    # Every step contributes to the gradient of the shared block.
    grads = []
    for t in range(5):
        model.zero_grad()
        model(x, steps=5, return_all=True)[:, t].sum().backward()
        grads.append(model.block.net[0].weight.grad.abs().sum().item())
    assert all(g > 0 for g in grads)
    assert torch.isfinite(seq).all()


def test_compare_supervision_runs_accepts_pairs_and_rejects_mismatches(tmp_path):
    import json
    import shutil

    from src.training import check_supervision_pair, compare_supervision_runs

    train_ds = _tiny_mazes(n=6, size=15, offset=900)
    val_ds = _tiny_mazes(n=4, size=15, offset=950)
    cfg = {
        "seed": 42,
        "model": {"name": "m2", "hidden_channels": 8, "train_iterations": 3},
        "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
        "training": {"optimizer": "adamw", "learning_rate": 0.005, "batch_size": 3, "max_epochs": 1},
        "compute": {"device": "cpu", "checkpoint_resume": False},
        "evaluation": {"probability_threshold": 0.5},
    }
    root = tmp_path / "pair"
    trained = run_supervision_ablation(cfg, train_ds, val_ds, root, seed=42)
    m1_dir, m2_dir = root / "m1-seed42", root / "m2-seed42"

    compared = compare_supervision_runs(m1_dir, m2_dir)
    assert compared["delta_m2_minus_m1"] == trained["delta_m2_minus_m1"]
    assert compared["m1"]["run_id"] == "m1-seed42"

    # Swapped runs, another learning rate or another training set are not a pair.
    with pytest.raises(ValueError, match="supervision 'mean', expected 'final'"):
        compare_supervision_runs(m2_dir, m1_dir)
    other = tmp_path / "other"
    shutil.copytree(m2_dir, other)
    meta = json.loads((other / "run_metadata.json").read_text(encoding="utf-8"))
    meta["config"]["training"]["learning_rate"] = 0.01
    meta["train_samples"] = 7
    (other / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=r"config training\.learning_rate differs: 0\.005 vs 0\.01"):
        compare_supervision_runs(m1_dir, other)

    # Run-identity hashes are compared when both runs recorded them.
    meta_m1 = json.loads((m1_dir / "run_metadata.json").read_text(encoding="utf-8"))
    meta_m2 = json.loads((m2_dir / "run_metadata.json").read_text(encoding="utf-8"))
    meta_m1["hashes"] = {"init_state_sha256": "a" * 64}
    meta_m2["hashes"] = {"init_state_sha256": "b" * 64}
    assert check_supervision_pair(meta_m1, meta_m2) == ["init_state_sha256 differs: aaaaaaaaaaaa vs bbbbbbbbbbbb"]
    meta_m2["hashes"] = {"init_state_sha256": "a" * 64}
    assert check_supervision_pair(meta_m1, meta_m2) == []
