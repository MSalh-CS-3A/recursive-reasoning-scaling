"""M0 block supervision is a training-only control for issue #20."""

from pathlib import Path

import pytest
import torch
import yaml

from src.models import build_model, check_model_contract
from src.training import compute_step_loss, seed_model_init, train_model
from src.training.losses import WeightedFreeWallBCELoss
from test_baseline_training import _synthetic_maze_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_m0_ds_config_only_changes_name_and_supervision():
    ref = yaml.safe_load((ROOT / "configs/exp_m0_compute.yaml").read_text())
    ds = yaml.safe_load((ROOT / "configs/exp_m0_ds.yaml").read_text())
    ref["model"]["name"] = "m0_ds"
    ref["training"]["supervision"] = "mean"
    assert ref == ds


@pytest.mark.parametrize("size", [15, 21, 31])
def test_block_readouts_and_gradients(size):
    seed_model_init(42)
    model = build_model({"name": "m0_ds", "hidden_channels": 8})
    x, y = _synthetic_maze_dataset(n=2, size=size).tensors
    assert check_model_contract(model, x, steps=2) is False
    seq = model.block_logits(x)
    assert seq.shape == (2, 8, 1, size, size)
    assert len({next(block.parameters()).data_ptr() for block in model.blocks}) == 8
    torch.testing.assert_close(seq[:, -1], model(x))
    loss = WeightedFreeWallBCELoss(1.0)
    mean = compute_step_loss(loss, seq, x, y)
    torch.testing.assert_close(mean, sum(loss(z, x, y) for z in seq.unbind(1)) / 8)
    seq.retain_grad()
    mean.backward()
    assert all(g.abs().sum() > 0 for g in seq.grad.unbind(1))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_uses_intermediate_losses_and_resumes(tmp_path):
    ds = _synthetic_maze_dataset(n=4)
    cfg = {"model": {"name": "m0_ds", "num_blocks": 2, "hidden_channels": 8},
           "training": {"max_epochs": 1, "batch_size": 4}, "compute": {"device": "cpu"}}
    seed_model_init(42)
    model = build_model(cfg["model"])
    with pytest.raises(ValueError, match="mean"):
        train_model(model, ds, ds, cfg, tmp_path)
    cfg["training"]["supervision"] = "mean"
    calls = []
    model.head.register_forward_hook(lambda m, args, out: calls.append(m.training))
    train_model(model, ds, ds, cfg, tmp_path)
    assert sum(calls) == 2
    cfg["training"]["max_epochs"] = 2
    resumed = train_model(build_model(cfg["model"]), ds, ds, cfg, tmp_path)
    assert resumed["training_stats"]["optimizer_steps"] == 2


@pytest.mark.parametrize("bad", [{"profile": "unknown"}, {"group": "bad"}, {"seeds": [42, 42]}, {"attempt": 0}])
def test_launcher_rejects_invalid_settings_before_training(tmp_path, bad):
    from src.training.m0_comparison import train_comparison

    settings = dict(profile="smoke", group="duo", seeds=[42], attempt=1)
    with pytest.raises(ValueError):
        train_comparison(tmp_path, tmp_path, **(settings | bad))
