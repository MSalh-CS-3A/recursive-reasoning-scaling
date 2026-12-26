"""Stability variants of M1/M2 (RMS state norm, ConvGRU update, progressive loss) and their summaries."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from test_intermediate_supervision import _tiny_mazes

from src.evaluation.trials import format_trials_markdown, summarize_trial_sweep, trial_label
from src.models import build_model, check_model_contract, count_parameters, estimate_conv_macs
from src.training import WeightedFreeWallBCELoss, progressive_loss, seed_model_init, train_model

VARIANTS = {
    "ref": {"update": "residual", "state_norm": "none", "hidden_channels": 64},
    "rms": {"update": "residual", "state_norm": "rms", "hidden_channels": 64},
    "gru": {"update": "gru", "state_norm": "none", "hidden_channels": 52},
}


def _model(variant: str, seed: int = 0, **overrides):
    seed_model_init(seed)
    return build_model({"name": "m1", "train_iterations": 8, **VARIANTS[variant], **overrides})


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_variants_follow_the_contract_and_stay_within_two_percent_of_m1(variant):
    model = _model(variant)
    params = count_parameters(model)
    macs = estimate_conv_macs(model, (1, 3, 15, 15), steps=8)
    assert abs(params / 77_441 - 1) <= 0.02
    assert abs(macs / 136_224_000 - 1) <= 0.025
    for size in (15, 21, 31):
        assert check_model_contract(model, torch.randn(2, 3, size, size), steps=64, probe_steps=[1, 8, 32]) is True


def test_rms_and_gru_states_stay_bounded_where_the_reference_grows():
    x = torch.randn(4, 3, 15, 15)
    rms = {}
    with torch.no_grad():
        for variant in VARIANTS:
            model = _model(variant)
            h = model.initial_state(x)
            h0_max = h.abs().max().item()
            for _ in range(64):
                h = model.step(h, x)
                if variant == "gru":
                    # A convex combination of the previous state and tanh(.) never leaves [-m, m].
                    assert h.abs().max().item() <= max(h0_max, 1.0) + 1e-5
            rms[variant] = h.pow(2).mean(dim=1).sqrt()
    assert torch.allclose(rms["rms"], torch.ones_like(rms["rms"]), atol=1e-3)
    assert rms["ref"].mean() > 100 * rms["gru"].mean()


def test_invalid_variant_settings_are_rejected():
    with pytest.raises(ValueError, match="update must be one of"):
        build_model({"name": "m1", "update": "lstm"})
    with pytest.raises(ValueError, match="state_norm must be one of"):
        build_model({"name": "m1", "state_norm": "batch"})
    with pytest.raises(ValueError, match="always reinjects"):
        build_model({"name": "m1", "update": "gru", "reinject_input": False})


@pytest.mark.parametrize("supervision", ["final", "mean"])
def test_progressive_loss_trains_only_the_last_k_steps(supervision):
    ds = _tiny_mazes(n=4, size=15, offset=1000)
    x, y = ds.tensors
    loss_fn = WeightedFreeWallBCELoss(pos_weight=5.0, lambda_wall=0.2)
    model = _model("rms", hidden_channels=16)
    gen = torch.Generator().manual_seed(3)
    loss = progressive_loss(model, x, y, loss_fn, max_steps=8, supervision=supervision, generator=gen)
    assert torch.isfinite(loss)
    loss.backward()
    # The detached prefix gives no gradient to the stem; the shared block always gets one.
    assert model.stem.weight.grad is None
    assert model.block.net[0].weight.grad.abs().sum() > 0

    # Same generator state, same draws and same loss.
    again = progressive_loss(
        model, x, y, loss_fn, max_steps=8, supervision=supervision, generator=torch.Generator().manual_seed(3)
    )
    assert torch.allclose(loss, again)
    with pytest.raises(ValueError, match="recurrent model"):
        progressive_loss(build_model({"name": "m0_compute", "hidden_channels": 8, "num_blocks": 2}),
                         x, y, loss_fn, max_steps=8, supervision="final", generator=gen)


def test_progressive_training_keeps_the_batch_order_and_logs_alpha(tmp_path):
    train_ds, val_ds = _tiny_mazes(n=6, size=15, offset=900), _tiny_mazes(n=4, size=15, offset=950)
    base = {
        "seed": 42,
        "model": {"name": "m2", "hidden_channels": 8, "train_iterations": 4, "update": "gru"},
        "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
        "training": {"optimizer": "adamw", "learning_rate": 0.005, "batch_size": 3, "max_epochs": 2,
                     "supervision": "mean"},
        "compute": {"device": "cpu", "checkpoint_resume": False},
        "evaluation": {"probability_threshold": 0.5},
    }
    prog = json.loads(json.dumps(base))
    prog["training"]["progressive"] = {"alpha": 0.5}
    metas = {}
    for name, cfg in (("standard", base), ("progressive", prog)):
        seed_model_init(42)
        metas[name] = train_model(build_model(cfg["model"]), train_ds, val_ds, cfg, tmp_path / name, run_id=name)
    assert metas["standard"]["hashes"] == metas["progressive"]["hashes"]
    assert metas["progressive"]["model_stats"]["progressive_alpha"] == 0.5
    assert metas["standard"]["model_stats"]["progressive_alpha"] is None

    bad = json.loads(json.dumps(prog))
    bad["training"]["progressive"] = {"alpha": 1.5}
    seed_model_init(42)
    with pytest.raises(ValueError, match="alpha must be in"):
        train_model(build_model(bad["model"]), train_ds, val_ds, bad, tmp_path / "bad")
    m0 = json.loads(json.dumps(prog))
    m0["model"] = {"name": "m0_compute", "hidden_channels": 8, "num_blocks": 2, "train_iterations": 4}
    with pytest.raises(ValueError, match="needs a recurrent model"):
        train_model(build_model(m0["model"]), train_ds, val_ds, m0, tmp_path / "m0")


def test_trial_configs_cover_the_three_updates_with_and_without_progressive_loss():
    labels = set()
    for path in sorted(Path("configs/trials").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        labels.add(trial_label(cfg))
        assert trial_label(cfg) == path.stem
        model = build_model(cfg["model"])
        assert abs(count_parameters(model) / 77_441 - 1) <= 0.02
        assert cfg["training"]["supervision"] == ("final" if cfg["model"]["name"] == "m1" else "mean")
    expected = {f"{m}_{b}{p}" for m in ("m1", "m2") for b in ("ref", "rms", "gru") for p in ("", "_prog")}
    assert labels == expected


def test_trial_summary_reads_sweeps_and_flags_stability(tmp_path):
    def per_step(rates):
        return [{"iteration": t, "strict_solve_rate": r} for t, r in zip((4, 8, 16, 64), rates, strict=True)]

    def sweep(path, variant_cfg, val, ood):
        data = {
            "seed": 42, "params": 77_441, "selected_threshold": 0.5, "train_iterations": 8,
            "config": {"model": {"name": "m1", **variant_cfg}, "training": {"supervision": "final"}},
            "results_by_threshold": {"0.5": {"splits": {
                "validation": {"per_step": per_step(val)}, "test_ood_l": {"per_step": per_step(ood)}}}},
        }
        path.mkdir(parents=True)
        (path / "sweep_summary.json").write_text(json.dumps(data), encoding="utf-8")
        return summarize_trial_sweep(path / "sweep_summary.json")

    collapsing = sweep(tmp_path / "a", {}, [0.1, 0.9, 0.05, 0.0], [0.0, 0.3, 0.02, 0.0])
    stable = sweep(tmp_path / "b", {"update": "gru"}, [0.2, 0.9, 0.91, 0.9], [0.0, 0.3, 0.45, 0.6])
    assert collapsing["variant"] == "m1_ref" and collapsing["stable"] is False
    assert stable["variant"] == "m1_gru" and stable["stable"] is True
    assert stable["splits"]["test_ood_l"]["best_budget"] == 64
    table = format_trials_markdown([collapsing, stable])
    assert "| `m1_gru` | 42 | 77,441 | yes | 0.900 / 0.910 (16) / 0.900 | 0.300 / 0.600 (64) / 0.600 | - |" in table
