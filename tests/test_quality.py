"""M4 evaluation head: frozen solver, causal selection and accounting."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.fresh import canonical_topology, fresh_mazes
from src.data.identity import read_manifest
from src.data.maze import path_mask, solve_bfs
from src.evaluation import selection as sel
from src.evaluation.answer_memory import confidence_steps
from src.evaluation.trajectories import paired_difference
from src.models.baseline import build_model
from src.models.quality import QualityHead
from src.training import quality as q

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/wilson_v2"
needs_data = pytest.mark.skipif(not (DATA / "train.npz").is_file(), reason="needs the frozen Wilson v2 data")


def test_head_size_and_invariance_to_the_state_scale():
    head = QualityHead(64, use_state=True, pool="mean")
    assert sum(p.numel() for p in head.parameters()) == 24_257
    x, h, p = torch.rand(2, 3, 9, 9), torch.randn(2, 64, 9, 9), torch.rand(2, 1, 9, 9)
    assert head(x, h, p).shape == (2,)
    torch.testing.assert_close(head(x, h, p), head(x, 1000 * h, p))
    light = QualityHead(64)
    assert sum(p.numel() for p in light.parameters()) == 5_825
    torch.testing.assert_close(light(x, h, p), light(x, -h, p))


@pytest.mark.parametrize("name", ["m2", "m3_ungated"])
def test_scores_follow_the_solver_trajectory_and_confidence_rule(name):
    torch.manual_seed(0)
    model = build_model({"name": name, "hidden_channels": 8}).eval().requires_grad_(False)
    x, y = torch.rand(5, 3, 7, 7), (torch.rand(5, 1, 7, 7) > 0.5).float()
    logits = model(x, steps=12, return_all=True)
    solved, scores = q.score_steps(model, {"state_max": QualityHead(8, use_state=True)}, x, y, 0.1, 12, batch=2)
    expected = ((logits >= 0.1) == y[:, None].bool()).flatten(2).all(-1)
    np.testing.assert_array_equal(solved, expected.numpy())
    np.testing.assert_array_equal(sel.selected_steps(scores["confidence"]) + 1, confidence_steps(logits, 8, 0.1).numpy())
    assert scores["state_max"].shape == (5, 12)


def test_selection_is_causal_keeps_the_earlier_tie_and_counts_the_oracle():
    scores = np.array([[9, 1, 3, 3, 5, 0]], dtype=float)
    assert sel.selected_steps(scores, anchor=2).tolist() == [[0, 1, 2, 2, 4, 4]]
    changed = scores.copy()
    changed[0, 5] = 99
    assert sel.selected_steps(changed, anchor=2)[0, :5].tolist() == [0, 1, 2, 2, 4]
    solved = np.array([[1, 0, 1, 0, 0, 0]], dtype=bool)
    result = sel.readouts(solved, {"confidence": scores}, [1, 0.2, 0.1, 0.9, 0, 0], anchor=2)
    assert result["confidence"][0].tolist() == [1, 0, 1, 1, 0, 0]
    assert result["oracle"][0].tolist() == [1, 0, 1, 1, 1, 1]
    assert result["fixed"][0].tolist() == [1, 0, 0, 0, 0, 0]


def test_judgement_compares_answers_of_the_same_maze():
    solved = np.array([[1, 0, 0], [1, 1, 1], [0, 1, 1]], dtype=bool)
    scores = np.array([[5.0, 1, 5], [0, 0, 0], [2, 1, 3]])
    result = sel.judgement(solved, scores, 1, 3)
    assert result == {"mixed": 2, "pair_accuracy": pytest.approx((0.75 + 0.5) / 2), "correct_choice": 1.0}
    assert sel.judgement(solved[1:2], scores[1:2], 1, 3)["pair_accuracy"] is None
    assert sel.brier(np.array([[True, False]]), np.zeros((1, 2)), 1, 2) == 0.25


@needs_data
def test_exact_answers_are_the_only_ones_without_a_local_violation():
    """The claim behind max pooling, checked on true paths and on every single-cell change."""
    x, y, _ = fresh_mazes(DATA, "test-local", 1)

    def locally_valid(maze, mask):
        padded = np.pad(mask, 1)
        degree = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        ends = (maze[1] + maze[2]).astype(bool)
        return bool((mask[ends] == 1).all() and not (mask * maze[0]).any()
                    and (degree[(mask == 1) & ends] == 1).all() and (degree[(mask == 1) & ~ends] == 2).all())

    for maze, target in zip(x.numpy(), y.numpy()[:, 0], strict=True):
        assert locally_valid(maze, target)
        for cell in np.ndindex(target.shape):
            changed = target.copy()
            changed[cell] = 1 - changed[cell]
            assert not locally_valid(maze, changed)


def test_paired_difference_interval():
    a, b = np.arange(100) < 60, np.arange(100) < 40
    result = paired_difference(a, b)
    assert result["difference"] == pytest.approx(0.2) and 0.1 < result["low"] < 0.2 < result["high"] < 0.3
    assert paired_difference(a, a) == {"difference": 0, "low": 0, "high": 0}


@needs_data
def test_fresh_mazes_are_new_labelled_and_reproducible():
    seen = set()
    x, y, info = fresh_mazes(DATA, "test-a", 3, exclude=seen)
    again = fresh_mazes(DATA, "test-a", 3)
    assert info == again[2] and torch.equal(x, again[0]) and info["n"] == 12
    other = fresh_mazes(DATA, "test-b", 3, exclude=seen)[2]
    assert other["x_sha256"] != info["x_sha256"]
    rows = read_manifest(DATA / "train.csv")
    with np.load(DATA / "train.npz") as archive:
        assert canonical_topology(archive["x"][0, 0].astype(bool)) == rows[0]["canonical_topology_sha256"]
    known = {r["canonical_topology_sha256"] for s in ("train", "validation", "test_ood_l") for r in read_manifest(DATA / f"{s}.csv")}
    for maze, target in zip(x.numpy(), y.numpy(), strict=True):
        walls = maze[0].astype(bool)
        assert canonical_topology(walls) not in known
        start, goal = (tuple(int(v) for v in np.argwhere(maze[c])[0]) for c in (1, 2))
        assert np.array_equal(target[0], path_mask(15, solve_bfs(walls, start, goal).path))


@needs_data
def test_smoke_run_trains_heads_on_a_frozen_solver_and_reuses_them(tmp_path):
    torch.manual_seed(0)
    config = {"seed": 42, "model": {"name": "m2", "hidden_channels": 8, "train_iterations": 8}}
    model = build_model(config["model"])
    dataset_id = json.loads((DATA / "dataset.json").read_text())["dataset_id"]
    folder = tmp_path / "phase1/m2/42"
    folder.mkdir(parents=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config, "selected_threshold": 0.5, "epoch": 1,
                "dataset_id": dataset_id}, folder / "best.pt")
    solvers = q.find_solvers(["m2"], [42, 123], tmp_path / "phase1", tmp_path)
    assert [s["arm"] for s in solvers] == ["phase 1"]
    run = tmp_path / "drive/runs/phase2/m2/h24/42"
    run.mkdir(parents=True)
    assert len(q.find_solvers(["m2"], [42], tmp_path / "phase1", tmp_path)) == 1  # an unfinished run is ignored
    (run / "run_metadata.json").write_text("{}")
    both = q.find_solvers(["m2"], [42], tmp_path / "phase1", tmp_path)
    assert [(s["arm"], s["checkpoint"]) for s in both][1] == ("horizon 24", run / "best.pt")
    entries = q.run_quality(solvers, tmp_path, DATA, device="cpu", smoke=True)
    stamp = (entries[0]["heads"] / "heads.pt").stat().st_mtime_ns
    entries = q.run_quality(solvers, tmp_path, DATA, device="cpu", smoke=True)
    assert (entries[0]["heads"] / "heads.pt").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="other settings"):
        q.train_quality(folder / "best.pt", entries[0]["heads"], DATA, epochs=1)
    summary = sel.evaluate_heads(entries, DATA, tmp_path / "report", device="cpu", smoke=True)
    assert "Criteria for M4" in summary and (tmp_path / "report/selection.png").is_file()
    assert sel.export_quality(entries, tmp_path / "report", tmp_path / "out.zip").stat().st_size > 1000


def test_missing_solvers_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="phase2_horizon"):
        q.find_solvers(["m2"], [42], tmp_path, tmp_path)
