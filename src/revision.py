"""Identify the repository checkout or the source bundle created by git archive."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Git substitutes the commit hash when exporting this file (see .gitattributes).
ARCHIVE_COMMIT = "$Format:%H$"


def git_commit_sha(required: bool = False) -> str | None:
    """Return the commit this source tree was taken from.

    A ``git archive`` export carries its commit in ``ARCHIVE_COMMIT``. That value wins over any
    repository found around the extracted files, including one created after extraction.
    Otherwise Git is queried in ``ROOT``. When the revision is unknown, return None, or raise
    RuntimeError if ``required`` is true.
    """
    if not ARCHIVE_COMMIT.startswith("$"):
        return ARCHIVE_COMMIT
    reason = "no .git directory and no git archive revision"
    if (ROOT / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as exc:
            reason = (exc.stderr or "").strip() or str(exc)
        except OSError as exc:
            reason = str(exc)
    if required:
        raise RuntimeError(f"Cannot determine the source revision of {ROOT}: {reason}")
    return None
