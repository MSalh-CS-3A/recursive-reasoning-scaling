from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from scripts.build_wilson_v2 import build_dataset_v2, matched_contrasts
from scripts.study_maze_difficulty import generate_dataset
from scripts.verify_wilson_v2 import validate_matches, verify_dataset_v2
from src.data.dataset import MazeDataset
from src.data.difficulty import symmetric_difficulty
from src.data.identity import array_digest, dataset_identity, manifest_digest
from src.data.maze import generate_maze, neighbors, sample_endpoints, solve_bfs


@pytest.mark.parametrize("seed", (42, 123, 456))
def test_symmetric_difficulty_and_leaf_pruning(seed):
    walls = generate_maze(15, "wilson", seed)
    s, g = sample_endpoints(15, seed + 1)
    forward, reverse = solve_bfs(walls, s, g), solve_bfs(walls, g, s)
    a, b = symmetric_difficulty(forward, reverse), symmetric_difficulty(reverse, forward)
    assert a["E_sg"] == b["E_gs"] and a["E_gs"] == b["E_sg"]
    for field in ("E_min", "E_max", "E_bi", "D", "half_L"):
        assert a[field] == b[field]
    assert a["E_min"] == min(forward.extra, reverse.extra)
    active = set(forward.distances)
    rounds = 0
    while active != set(forward.path):
        leaves = {v for v in active - {s, g} if sum(w in active for w in neighbors(v, 15)) == 1}
        assert leaves and not leaves.intersection(forward.path)
        active.difference_update(leaves)
        rounds += 1
    assert rounds == a["D"]


def test_identity_uses_content_not_archive():
    array = np.arange(48, dtype=np.uint8).reshape(2, 3, 8)
    assert array_digest(array) == array_digest(np.asfortranarray(array))
    assert array_digest(array) != array_digest(array.reshape(2, 24))
    assert manifest_digest([{"b": "2", "a": "1"}]) == manifest_digest([{"a": 1, "b": 2}])
    assert dataset_identity({"size_test_samples": {21: 100}}, {"x": array_digest(array)}) == dataset_identity(
        {"size_test_samples": {"21": 100}}, {"x": array_digest(array)})


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    path = tmp_path_factory.mktemp("calibration-v2")
    generate_dataset([15, 21, 31], [42], 500, path)
    return path


def test_v2_build_audit_recompression_and_loader(tmp_path, calibration):
    config = yaml.safe_load(Path("configs/wilson_v2.yaml").read_text())
    config["samples_per_cell"] = {split: 15 for split in config["samples_per_cell"]}
    config["size_test_samples"] = {21: 40, 31: 40}
    config["max_candidates"] = 15000
    root = tmp_path / "dataset"
    metadata = build_dataset_v2(config, calibration, root)
    assert metadata["accepted"] == 335
    audit = verify_dataset_v2(root, calibration)
    assert audit["all_canonical_content_hashes_match"] and audit["all_symmetric_metrics_invariant"]
    assert audit["archive_file_checksums_match"] and audit["overlap_with_calibration"] == 0
    assert audit["matched_groups"]
    for split, size in (("train", 15), ("test_size_21", 21), ("test_size_31", 31)):
        ds = MazeDataset(root, split)
        x, y, info = next(iter(DataLoader(ds, batch_size=4)))
        assert x.shape == (4, 3, size, size) and y.shape == (4, 1, size, size)
        assert x.dtype == torch.float32 and torch.equal(info["E_min"], torch.minimum(info["E_sg"], info["E_gs"]))
    # Repack an archive using a different ZIP compression method. Its physical
    # hash changes, while the canonical identity and full audit still agree.
    archive_path = root / "test_id.npz"
    with np.load(archive_path) as old:
        x, y = old["x"], old["y"]
    np.savez(archive_path, x=x, y=y)
    repacked = verify_dataset_v2(root, calibration)
    assert repacked["dataset_id"] == audit["dataset_id"]
    assert repacked["different_physical_files"] == ["test_id.npz"]
    assert not repacked["archive_file_checksums_match"]


def test_exact_matching_is_balanced_and_held_out():
    config = {"raster_size": 15, "size_test_samples": {21: 1, 31: 1}}
    from scripts.build_wilson_dataset import SPLIT_CELLS
    samples = {split: [] for split in SPLIT_CELLS}
    for split, cells in SPLIT_CELLS.items():
        for cell in cells:
            length_band, e = cell.split("-")
            samples[split].append({"id": f"{split}-{cell}", "split": split, "size": 15,
                                   "L": {"low": 14, "medium": 18, "high": 24}[length_band],
                                   "E_min": {"low": 10, "medium": 20, "high": 30}[e],
                                   "l_band": length_band, "e_band": e})
    for size in (21, 31):
        split = f"test_size_{size}"
        samples[split] = [{"id": split, "split": split, "size": size, "L": 18, "E_min": 20}]
    matches = matched_contrasts(samples, config)
    counts = validate_matches(matches, config)
    assert len(counts) == 7 and set(counts.values()) == {1}
    invalid = [row.copy() for row in matches]
    invalid[0]["L"] += 2
    with pytest.raises(ValueError, match="matching constraint"):
        validate_matches(invalid, config)
