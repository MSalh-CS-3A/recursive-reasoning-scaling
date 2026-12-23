"""Portable dataset identity over canonical numeric data and ordered manifests."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def canonical_digest(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def manifest_digest(rows: list[dict]) -> str:
    """CSV values are canonical strings; row order is part of the identity."""
    return canonical_digest([{key: str(value) for key, value in row.items()} for row in rows])


def array_digest(array: np.ndarray) -> str:
    """Include shape, dtype and C-order bytes, independent of NPZ compression."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(canonical_json({"shape": list(array.shape), "dtype": array.dtype.str}))
    digest.update(b"\0")
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def split_content_digest(rows: list[dict], x: np.ndarray, y: np.ndarray) -> dict[str, str]:
    return {"manifest": manifest_digest(rows), "x": array_digest(x), "y": array_digest(y)}


def dataset_identity(config: dict, content: dict) -> str:
    # YAML can represent numeric mapping keys; JSON metadata uses strings.
    normalized_config = json.loads(json.dumps(config))
    return canonical_digest({"schema": "wilson-content-v2", "config": normalized_config, "content": content})
