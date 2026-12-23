"""Strict path validation for predicted maze masks without BFS repair.

Implements the evaluation contract in docs/EXPERIMENTS.md (issue #3):
- All selected cells must be traversable (no wall violations).
- Both start and goal endpoints must be selected.
- The induced 4-neighbor subgraph over selected cells must be a single simple
  path from start to goal: connected, endpoint degree 1, interior degree 2,
  with no extra components, branches, or cycles.
- The degenerate case start == goal is handled explicitly.
- A separate permissive connectivity diagnostic is reported without ever being
  conflated with strict solve rate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.data.maze import Coord


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of strict and permissive validation on a single predicted mask."""

    strict_valid: bool
    optimal: bool
    permissive_connected: bool
    predicted_length: int | None
    optimal_length: int | None
    length_ratio: float | None
    failure_reason: str | None
    num_selected: int
    num_wall_violations: int
    num_components: int


def _to_bool_2d(array: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (or [1, H, W]), got shape {arr.shape}")
    return arr.astype(bool, copy=False)


def extract_endpoints(x_sample: np.ndarray) -> tuple[np.ndarray, Coord, Coord]:
    """Extract (walls, start, goal) from a [3, H, W] maze input tensor/array."""
    arr = np.asarray(x_sample)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"Expected input shape (3, H, W), got {arr.shape}")
    walls = arr[0] > 0.5
    start_coords = np.argwhere(arr[1] > 0.5)
    goal_coords = np.argwhere(arr[2] > 0.5)
    if len(start_coords) != 1 or len(goal_coords) != 1:
        raise ValueError(
            f"Expected exactly 1 start and 1 goal cell, got {len(start_coords)} start and {len(goal_coords)} goal"
        )
    start = (int(start_coords[0, 0]), int(start_coords[0, 1]))
    goal = (int(goal_coords[0, 0]), int(goal_coords[0, 1]))
    return walls, start, goal


def _bfs_component(selected: set[Coord], origin: Coord, height: int, width: int) -> set[Coord]:
    visited = {origin}
    queue = deque([origin])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                nxt = (nr, nc)
                if nxt in selected and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return visited


def _count_components(selected: set[Coord], height: int, width: int) -> int:
    remaining = set(selected)
    components = 0
    while remaining:
        origin = next(iter(remaining))
        comp = _bfs_component(selected, origin, height, width)
        remaining -= comp
        components += 1
    return components


def validate_predicted_mask(
    walls: np.ndarray,
    start: Coord,
    goal: Coord,
    pred_mask: np.ndarray,
    optimal_length: int | None = None,
) -> ValidationResult:
    """Validate a binary predicted path mask strictly without any BFS repair."""
    wall_grid = _to_bool_2d(walls, "walls")
    pred_grid = _to_bool_2d(pred_mask, "pred_mask")
    if wall_grid.shape != pred_grid.shape:
        raise ValueError(f"Shape mismatch: walls {wall_grid.shape} vs pred_mask {pred_grid.shape}")

    height, width = wall_grid.shape
    for label, cell in (("start", start), ("goal", goal)):
        if not (0 <= cell[0] < height and 0 <= cell[1] < width):
            raise ValueError(f"{label} coordinate out of bounds: {cell} for grid {wall_grid.shape}")

    selected_coords = np.argwhere(pred_grid)
    selected: set[Coord] = {(int(r), int(c)) for r, c in selected_coords}
    num_selected = len(selected)
    num_wall_violations = int((pred_grid & wall_grid).sum())

    if num_selected == 0:
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=False,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="empty_prediction",
            num_selected=0,
            num_wall_violations=0,
            num_components=0,
        )

    num_components = _count_components(selected, height, width)

    if num_wall_violations > 0:
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=False,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="wall_violation",
            num_selected=num_selected,
            num_wall_violations=num_wall_violations,
            num_components=num_components,
        )

    if start not in selected or goal not in selected:
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=False,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="missing_endpoint",
            num_selected=num_selected,
            num_wall_violations=0,
            num_components=num_components,
        )

    # Permissive connectivity: all selected cells are traversable, endpoints are selected,
    # and goal is reachable from start within the predicted mask (still no BFS repair).
    start_component = _bfs_component(selected, start, height, width)
    permissive_connected = goal in start_component

    # Explicit handling of the degenerate start == goal case.
    if start == goal:
        if num_selected == 1:
            pred_len = 0
            is_opt = optimal_length == 0 if optimal_length is not None else False
            ratio = 1.0 if optimal_length == 0 else None
            return ValidationResult(
                strict_valid=True,
                optimal=is_opt,
                permissive_connected=True,
                predicted_length=pred_len,
                optimal_length=optimal_length,
                length_ratio=ratio,
                failure_reason=None,
                num_selected=1,
                num_wall_violations=0,
                num_components=1,
            )
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=True,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="start_equals_goal_extra_cells",
            num_selected=num_selected,
            num_wall_violations=0,
            num_components=num_components,
        )

    # Strict connectivity: single connected component covering all selected cells.
    if not permissive_connected or len(start_component) != num_selected:
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=permissive_connected,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="disconnected",
            num_selected=num_selected,
            num_wall_violations=0,
            num_components=num_components,
        )

    # Exact simple-path degree characterization on a connected subgraph with distinct endpoints:
    # deg(start) == 1, deg(goal) == 1, and deg(v) == 2 for every interior vertex v.
    degrees = {}
    for cell in selected:
        r, c = cell
        deg = 0
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and (nr, nc) in selected:
                deg += 1
        degrees[cell] = deg

    if degrees[start] != 1 or degrees[goal] != 1:
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=True,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="endpoint_degree",
            num_selected=num_selected,
            num_wall_violations=0,
            num_components=1,
        )

    if any(deg != 2 for cell, deg in degrees.items() if cell != start and cell != goal):
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=True,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason="interior_degree",
            num_selected=num_selected,
            num_wall_violations=0,
            num_components=1,
        )

    predicted_length = num_selected - 1
    if optimal_length is None:
        optimal = False
        length_ratio = None
    else:
        optimal = predicted_length == optimal_length
        length_ratio = predicted_length / optimal_length if optimal_length > 0 else None

    return ValidationResult(
        strict_valid=True,
        optimal=optimal,
        permissive_connected=True,
        predicted_length=predicted_length,
        optimal_length=optimal_length,
        length_ratio=length_ratio,
        failure_reason=None,
        num_selected=num_selected,
        num_wall_violations=0,
        num_components=1,
    )
