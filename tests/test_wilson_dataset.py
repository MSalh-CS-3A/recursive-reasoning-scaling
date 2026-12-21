from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from scripts.build_wilson_dataset import (
    CELLS, SPLIT_CELLS, build_dataset, canonical_topology_sha256, classify_difficulty,
)
from scripts.study_maze_difficulty import generate_dataset
from scripts.verify_wilson_dataset import verify_dataset
from src.data.dataset import MazeDataset
from src.data.maze import generate_maze, path_mask, solve_bfs


@pytest.mark.parametrize("length,extra,cell", [
    (2, 0, "low-low"), (14, 24, "low-low"), (16, 24, "medium-low"),
    (22, 25, "medium-medium"), (24, 39, "high-medium"), (16, 40, "medium-high"),
    (14, 40, "low-high"), (24, 40, "high-high"),
])
def test_difficulty_boundaries(length, extra, cell):
    assert classify_difficulty(length, extra, [16, 24], [25, 40]) == cell


def test_square_symmetry_hash():
    maze = generate_maze(15, "wilson", 42)
    expected = canonical_topology_sha256(maze)
    for rotation in range(4):
        rotated = np.rot90(maze, rotation)
        assert canonical_topology_sha256(rotated) == expected
        assert canonical_topology_sha256(np.fliplr(rotated)) == expected
    assert canonical_topology_sha256(generate_maze(15, "wilson", 43)) != expected


@pytest.fixture(scope="module")
def small_config():
    config = yaml.safe_load(Path("configs/wilson_v1.yaml").read_text())
    config["samples_per_cell"] = {split: 2 for split in SPLIT_CELLS}
    config["max_candidates"] = 5000
    return config


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    folder = tmp_path_factory.mktemp("calibration")
    generate_dataset([15], [42], 300, folder)
    return folder


def test_dataset_splits_labels_and_loader(tmp_path, calibration, small_config):
    output = tmp_path / "dataset"
    metadata = build_dataset(small_config, calibration, output)
    repeat = build_dataset(small_config, calibration, tmp_path / "repeat")
    assert metadata["dataset_id"] == repeat["dataset_id"]
    assert metadata["files_sha256"] == repeat["files_sha256"]
    assert set(metadata["calibration"]["counts_per_cell"]) == set(CELLS)
    with np.load(calibration / "mazes_15.npz") as archive:
        excluded = {canonical_topology_sha256(w) for w in archive["x"][:, 0]}
    hashes = set()
    for split, cells in SPLIT_CELLS.items():
        assert metadata["splits"][split]["cell_counts"] == {cell: 2 for cell in cells}
        ds = MazeDataset(output, split)
        assert len(ds) == 2 * len(cells)
        for x, y, row in ds:
            assert x.shape == (3, 15, 15) and y.shape == (1, 15, 15)
            assert x.dtype == y.dtype == torch.float32
            assert row["canonical_topology_sha256"] not in hashes | excluded
            assert row["difficulty_cell"] in cells
            hashes.add(row["canonical_topology_sha256"])
            walls = x[0].numpy().astype(bool)
            solution = solve_bfs(walls, (row["start_row"], row["start_col"]), (row["goal_row"], row["goal_col"]))
            assert np.array_equal(y[0].numpy(), path_mask(15, solution.path))
            assert (row["L"], row["W"], row["E"]) == (solution.length, solution.work, solution.extra)
        limited = MazeDataset(output, split, per_cell_limit=1)
        assert len(limited) == len(cells)
        bx, by, batch_metadata = next(iter(DataLoader(limited, batch_size=len(cells))))
        assert bx.shape == (len(cells), 3, 15, 15) and by.shape == (len(cells), 1, 15, 15)
        assert batch_metadata["L"].shape == (len(cells),)
    assert len(hashes) == metadata["accepted"]
    audit = verify_dataset(output, calibration)
    assert audit["verified_samples"] == len(hashes)
    assert audit["all_bfs_targets_match"] and audit["overlap_with_calibration"] == 0
    with pytest.raises(FileExistsError):
        build_dataset(small_config, calibration, output)
    with pytest.raises(ValueError, match="per_cell_limit exceeds"):
        MazeDataset(output, "train", per_cell_limit=3)
