"""Data scripts must know their source revision before generating or writing anything."""

import sys

import pytest

from scripts import build_wilson_dataset, build_wilson_v2, study_maze_difficulty


def unknown_revision(required: bool = False):
    raise RuntimeError("Cannot determine the source revision")


@pytest.mark.parametrize(
    "build", [build_wilson_dataset.build_dataset, build_wilson_v2.build_dataset_v2], ids=["v1", "v2"]
)
def test_dataset_builders_check_the_revision_first(tmp_path, monkeypatch, build):
    monkeypatch.setattr(sys.modules[build.__module__], "git_commit_sha", unknown_revision)
    destination = tmp_path / "datasets" / "wilson"
    with pytest.raises(RuntimeError, match="source revision"):
        build({}, tmp_path / "calibration", destination)
    assert not destination.parent.exists()


def test_difficulty_study_checks_the_revision_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(study_maze_difficulty, "git_commit_sha", unknown_revision)
    output, report = tmp_path / "outputs", tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        "study_maze_difficulty", "--sizes", "9", "--seeds", "1", "--samples-per-seed", "1",
        "--output", str(output), "--report", str(report),
    ])
    with pytest.raises(RuntimeError, match="source revision"):
        study_maze_difficulty.main()
    assert not output.exists() and not report.exists()
