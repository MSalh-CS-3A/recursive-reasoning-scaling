"""Source provenance in an extracted experiment bundle."""

import pytest

from src import revision


@pytest.mark.parametrize("embedded,expected", [("$Format:%H$", None), ("a" * 40, "a" * 40)])
def test_exported_source_uses_its_own_revision(tmp_path, monkeypatch, embedded, expected):
    monkeypatch.setattr(revision, "ROOT", tmp_path)
    monkeypatch.setattr(revision, "ARCHIVE_COMMIT", embedded)
    assert revision.git_commit_sha() == expected
