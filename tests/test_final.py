"""Final evaluation: fresh larger grids, single use, causal readouts and intervals."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.fresh import canonical_topology, fresh_mazes
from src.data.identity import read_manifest
from src.data.maze import solve_bfs
from src.evaluation import final
from src.evaluation.trajectories import paired_difference
from src.models.baseline import build_model
from src.models.quality import QualityHead

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/wilson_v2"
needs_data = pytest.mark.skipif(not (DATA / "train.npz").is_file(), reason="needs the frozen Wilson v2 data")


@needs_data
def test_larger_grids_keep_their_natural_difficulty_and_are_new():
    x, y, info = fresh_mazes(DATA, "unit-size", 6, size=21)
    assert x.shape == (6, 3, 21, 21) and info["like"] is None
    old = {r["canonical_topology_sha256"] for r in read_manifest(DATA / "test_size_21.csv")}
    for maze, mask in zip(x.numpy().astype(np.uint8), y.numpy(), strict=True):
        start, goal = (tuple(map(int, np.argwhere(maze[c])[0])) for c in (1, 2))
        assert solve_bfs(maze[0], start, goal).length == mask.sum() - 1
        assert canonical_topology(maze[0]) not in old


@needs_data
def test_final_set_is_drawn_once_without_shared_topologies(tmp_path):
    protocol = {"name": "t", "purpose": "unit-final", "protocol_sha256": "p",
                "splits": {"test_ood_le": {"like": "test_ood_le", "count": 3}, "test_size_21": {"size": 21, "count": 3}}}
    final.build_final_set(protocol, DATA, tmp_path / "a", set())
    with np.load(tmp_path / "a/test_ood_le.npz") as first:
        topologies = set(first["topology"].tolist())
        assert len(topologies) == 3 and (first["length"] >= 24).all()
    final.build_final_set(protocol, DATA, tmp_path / "b", topologies)
    with np.load(tmp_path / "b/test_ood_le.npz") as second:
        assert not topologies & set(second["topology"].tolist())
    with pytest.raises(FileExistsError):
        final.build_final_set(protocol, DATA, tmp_path / "a", set())


def test_outcomes_use_scores_only_and_stop_at_the_budget():
    solved = np.array([[1, 0, 1, 0, 1], [0, 1, 0, 0, 1]], bool)
    m4 = np.array([[9, 1, 3, 2, 8], [9, 1, 2, 2, 8]], np.float32)
    saved = {"s/solved": solved, "s/m4": m4, "s/confidence": -m4}
    result = {k: v.tolist() for k, v in final.outcomes(saved, "s", anchor=2, budget=4).items()}
    assert result == {"start": [False, True], "last": [False, False], "m4": [True, False],
                      "confidence": [False, True], "oracle": [True, True]}


def test_mean_difference_matches_the_single_solver_interval():
    rng = np.random.default_rng(1)
    a, b = rng.random(500) < 0.8, rng.random(500) < 0.6
    one, pair = final.mean_difference(a[None], b[None]), paired_difference(a, b)
    assert one["difference"] == pytest.approx(pair["difference"])
    assert (one["low"], one["high"]) == pytest.approx((pair["low"], pair["high"]), abs=0.01)
    assert final.mean_difference(np.stack([a, b]), np.stack([b, a]))["difference"] == pytest.approx(0)


def test_solver_runs_once_with_the_frozen_files_and_writes_every_table(tmp_path):
    torch.manual_seed(0)
    config = {"model": {"name": "m2", "hidden_channels": 8}, "seed": 1}
    model = build_model(config["model"])
    torch.save({"config": config, "model_state_dict": model.state_dict(), "selected_threshold": 0.5}, tmp_path / "best.pt")
    torch.save({"state_channels": 8, "heads": {"mask_max": QualityHead(8).state_dict()}}, tmp_path / "heads.pt")
    solver = {"role": "primary", "run": "r", "seed": 1, "path": "best.pt", "sha256": final.file_sha256(tmp_path / "best.pt")}
    head = {"path": "heads.pt", "variant": "mask_max", "sha256": final.file_sha256(tmp_path / "heads.pt")}
    protocol = {"name": "t", "protocol_sha256": "p", "weights_root": str(tmp_path), "anchor": 2, "budget": 4, "head": head,
                "solvers": [solver], "splits": {"test_id": {}, "test_ood_l": {}}}
    x, y = torch.rand(6, 3, 7, 7), (torch.rand(6, 1, 7, 7) > 0.5).float()
    data = {s: (x, y) for s in protocol["splits"]}
    with pytest.raises(ValueError, match="differs"):
        final.evaluate_solver(protocol | {"head": head | {"sha256": "x"}}, solver, data, tmp_path / "out")
    final.evaluate_solver(protocol, solver, data, tmp_path / "out")
    with pytest.raises(FileExistsError):
        final.evaluate_solver(protocol, solver, data, tmp_path / "out")
    (tmp_path / "final_set.json").write_text("{}")
    text = final.write_results(protocol, tmp_path, tmp_path / "out", tmp_path / "report")
    assert "| Mean | M4 at step 16 |" in text and "NOT MET: OOD-L above step 8" in text
    assert {p.name for p in (tmp_path / "report").iterdir()} == {"solved.csv", "differences.csv", "results.json", "tables.md"}
