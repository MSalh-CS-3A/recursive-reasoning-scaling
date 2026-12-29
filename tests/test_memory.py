"""Generic two-state refinement, budget consistency and paired controls."""

import pytest
import torch

from src.models import build_model, check_model_contract, count_parameters, estimate_conv_macs
from src.training import seed_model_init


@pytest.mark.parametrize("size", [15, 21, 31])
def test_memory_is_generic_and_differentiable(size):
    seed_model_init(42)
    net = build_model({"name": "m3", "in_channels": 5, "hidden_channels": 8})
    x = torch.randn(2, 5, size, size)
    # Five continuous channels deliberately have no maze semantics.
    assert check_model_contract(build_model({"name": "m3"}), x[:, :3], steps=5)
    torch.testing.assert_close(net(x, steps=3), net(x, steps=5, return_all=True)[:, 2])
    seq = net(x, steps=8, return_all=True)
    assert seq.shape == (2, 8, 1, size, size)
    seq[:, -1].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in net.parameters())
    with torch.no_grad():
        assert torch.isfinite(net(x, steps=64)).all()
    with pytest.raises(ValueError):
        net(x, steps=0)


def test_comparable_budget():
    m2, m3 = [build_model({"name": name}) for name in ("m2", "m3")]
    for metric in (count_parameters, estimate_conv_macs):
        assert abs(metric(m3) / metric(m2) - 1) < 0.02


def test_retention_matches_by_id_and_counts_switches(tmp_path):
    from src.evaluation.retention import retention_table

    path = tmp_path / "example.csv"
    data = "model_name,seed,split,steps,threshold_policy,maze_id,solved\n"
    for step, maze, ok in [(8, "a", 1), (8, "b", 0), (16, "b", 1), (16, "a", 0)]:
        data += f"m3,42,id,{step},calibrated,{maze},{ok}\n"
    path.write_text(data)
    assert "1/2 | 0 | 1 | 1 | 50.00%" in retention_table([path])
    path.write_text(data.replace("16,calibrated,b", "16,calibrated,c"))
    with pytest.raises(ValueError, match="differ"):
        retention_table([path])


def test_training_rejects_unmatched_settings(tmp_path):
    from src.training.memory_trial import train_memory_trial
    from src.training.m0_comparison import WILSON_V2
    from pathlib import Path

    configs = Path(__file__).resolve().parents[1] / "configs"
    (tmp_path / "dataset.json").write_text('{"dataset_id":"' + WILSON_V2 + '"}')
    with pytest.raises(ValueError, match="Match width"):
        train_memory_trial([configs / "exp_m3.yaml", configs / "pilot_m3_ungated.yaml"],
                           tmp_path, tmp_path, seed=42, attempt=1)


def test_confidence_policy_is_causal_keeps_whole_maps_and_breaks_ties_early():
    from src.evaluation.answer_memory import compare_readouts, confidence_steps

    seq = torch.tensor([[[[[9., 9.]]], [[[3., -3.]]], [[[-3., 3.]]], [[[-5., 5.]]]]])
    steps = confidence_steps(seq, 2)
    assert steps.tolist() == [[1, 2, 2, 4]]
    assert torch.equal(steps[:, :3], confidence_steps(seq[:, :3], 2))
    target = torch.tensor([[[[1., 0.]]]])
    raw, memory, _, late = compare_readouts(seq, target, 2, 0., [2, 3, 4])
    assert raw["lost"] == 1 and memory["lost"] == 0
    assert memory["kept_continuously"] == 1 and late["lost"] == 1
    with pytest.raises(ValueError):
        confidence_steps(seq, 5)


def test_reuse_m2_only_for_matched_trials(tmp_path):
    import json

    from src.training.m0_comparison import WILSON_V2
    from src.training.memory_trial import include_m2_reference, memory_archive

    new = tmp_path / "memory/runs/exp_m3/42/01"
    old = tmp_path / "m0-comparison/full/m2/42/01"
    for directory, name in [(new, "m3"), (old, "m2")]:
        directory.mkdir(parents=True)
        meta = {
            "seed": 42, "git_commit": "example", "dataset_id": WILSON_V2,
            "config": {"model": {"name": name, "hidden_channels": 64, "train_iterations": 8},
                       "training": {"max_epochs": 50}, "loss": {"lambda_wall": 0.2}},
            "hashes": {"train_ids_sha256": "a", "val_ids_sha256": "b", "epoch_orders_sha256": "c"},
        }
        (directory / "run_metadata.json").write_text(json.dumps(meta))
    assert include_m2_reference([new], None) == [new]
    with pytest.raises(FileNotFoundError):
        include_m2_reference([new], old)
    (old / "best.pt").touch()
    assert include_m2_reference([new], old) == [new, old]
    assert memory_archive([new, old]) == tmp_path / "memory/runs/exp_m3-m2-42-01.zip"
    meta["hashes"]["epoch_orders_sha256"] = "different"
    (old / "run_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="unmatched"):
        include_m2_reference([new], old)
