"""Phase 2 training from detached states and trajectory accounting."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluation.trajectories import transition_rows
from src.models.baseline import build_model
from src.training import horizon as hz

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["m2", "m3_ungated", "m3"])
def test_window_matches_the_model_and_only_differentiates_the_suffix(name):
    torch.manual_seed(0)
    model = build_model({"name": name, "hidden_channels": 4})
    x = torch.rand(2, 3, 7, 7)
    full = model(x, steps=13, return_all=True)
    torch.testing.assert_close(hz.window_logits(model, x, 5), full[:, 5:])
    torch.testing.assert_close(hz.logits_at(model, x, (3, 13))[13], full[:, 12].detach())
    hz.window_logits(model, x, 5).sum().backward()
    assert model.stem.weight.grad is None
    assert model.block.net[0].weight.grad.abs().sum() > 0
    model.zero_grad()
    hz.window_logits(model, x, 0).sum().backward()
    assert model.stem.weight.grad.abs().sum() > 0


def test_prefix_draws_are_reproducible_and_bounded():
    draws = [[hz.draw_prefix(g, 6) for _ in range(400)] for g in
             (torch.Generator().manual_seed(1), torch.Generator().manual_seed(1))]
    assert draws[0] == draws[1]
    assert set(draws[0]) == set(range(7))
    assert 150 < draws[0].count(0) < 250
    assert hz.draw_prefix(torch.Generator(), 0) == 0


def test_transitions_count_kept_lost_and_gained():
    solved = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
    assert transition_rows(solved, anchor=1)[1] == {
        "step": 2, "n": 4, "solved": 2, "kept": 1, "kept_throughout": 1, "lost": 1, "gained": 1}
    assert transition_rows(np.array([[1, 0, 1]], dtype=bool), anchor=1)[2]["kept_throughout"] == 0
    with pytest.raises(ValueError):
        transition_rows(solved, anchor=4)


def test_invalid_requests_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="horizon"):
        hz.train_horizon(tmp_path / "best.pt", tmp_path, tmp_path, horizon=-1)
    with pytest.raises(ValueError, match="control"):
        hz.run_phase2(["m2"], [24], [42], phase1_root=tmp_path, runs_root=tmp_path, data_root=tmp_path,
                      source_root=ROOT, device="cpu")


@pytest.mark.skipif(not (ROOT / "data/wilson_v2/train.npz").is_file(), reason="needs the frozen Wilson v2 data")
def test_smoke_run_trains_evaluates_and_reuses(tmp_path):
    from src.evaluation.trajectories import evaluate_entries, export_results

    args = dict(phase1_root=tmp_path / "none", runs_root=tmp_path, data_root=ROOT / "data/wilson_v2",
                source_root=ROOT, device="cpu", smoke=True)
    entries = hz.run_phase2(["m2"], [0, 4], [42], **args)
    assert [e["arm"] for e in entries] == ["phase 1", "control (8 steps)", "horizon 4"]
    metas = [json.loads((e["checkpoint"].parent / "run_metadata.json").read_text()) for e in entries[1:]]
    assert metas[0]["settings"]["phase1_sha256"] == metas[1]["settings"]["phase1_sha256"]
    before = entries[2]["checkpoint"].stat().st_mtime_ns
    assert hz.run_phase2(["m2"], [0, 4], [42], **args)[2]["checkpoint"].stat().st_mtime_ns == before
    summary = evaluate_entries(entries, args["data_root"], tmp_path / "report", device="cpu", smoke=True)
    assert "Horizon minus control" in summary and "| m2 | 42 | horizon 4 | OOD-L |" in summary and (tmp_path / "report/curves.png").is_file()
    assert export_results(entries, tmp_path / "report", tmp_path / "out.zip").stat().st_size > 1000
