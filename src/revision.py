"""Identify the repository checkout or the source bundle created by git archive."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Git substitutes the commit hash when exporting this file (see .gitattributes).
ARCHIVE_COMMIT = "$Format:%H$"


def git_commit_sha() -> str | None:
    """Return the project revision even when extracted inside another checkout."""
    if not (ROOT / ".git").exists():
        return None if ARCHIVE_COMMIT.startswith("$") else ARCHIVE_COMMIT
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None
