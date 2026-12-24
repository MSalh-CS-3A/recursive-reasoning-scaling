"""Source provenance in a checkout and in an extracted experiment bundle."""

import subprocess

import pytest

from src import revision

PLACEHOLDER = "$Format:%H$"


@pytest.mark.parametrize("embedded,expected", [(PLACEHOLDER, None), ("a" * 40, "a" * 40)])
def test_exported_source_uses_its_own_revision(tmp_path, monkeypatch, embedded, expected):
    monkeypatch.setattr(revision, "ROOT", tmp_path)
    monkeypatch.setattr(revision, "ARCHIVE_COMMIT", embedded)
    assert revision.git_commit_sha() == expected


def test_exported_revision_wins_over_a_repository_created_after_extraction(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(revision, "ROOT", tmp_path)
    monkeypatch.setattr(revision, "ARCHIVE_COMMIT", "b" * 40)
    assert revision.git_commit_sha(required=True) == "b" * 40


def test_unknown_revision_raises_when_required(tmp_path, monkeypatch):
    monkeypatch.setattr(revision, "ROOT", tmp_path)
    monkeypatch.setattr(revision, "ARCHIVE_COMMIT", PLACEHOLDER)
    with pytest.raises(RuntimeError, match="no .git directory"):
        revision.git_commit_sha(required=True)


def test_failed_git_query_is_reported_when_required(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(revision, "ROOT", tmp_path)
    monkeypatch.setattr(revision, "ARCHIVE_COMMIT", PLACEHOLDER)

    def refuse(command, **kwargs):
        raise subprocess.CalledProcessError(128, command, stderr="fatal: detected dubious ownership\n")

    monkeypatch.setattr(revision.subprocess, "run", refuse)
    assert revision.git_commit_sha() is None
    with pytest.raises(RuntimeError, match="dubious ownership"):
        revision.git_commit_sha(required=True)


def test_checkout_keeps_the_export_placeholder():
    if not (revision.ROOT / ".git").exists():
        pytest.skip("only a Git checkout keeps the unexpanded placeholder")
    assert revision.ARCHIVE_COMMIT == PLACEHOLDER
