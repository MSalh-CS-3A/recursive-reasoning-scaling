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

Failure flags are computed independently of each other, so a single prediction
can carry several of them (for example a wall violation and a gap). The single
``failure_reason`` is the first flag in ``FAILURE_PRECEDENCE``, kept for compact
tables; aggregate failure statistics should use ``failure_flags``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.data.maze import Coord


# Fixed precedence used only to pick the primary ``failure_reason``.
# - empty_prediction: no cell selected (exclusive: the other checks are vacuous).
# - wall_violation: at least one selected cell is a wall.
# - missing_endpoint: start or goal is not selected.
# - start_equals_goal_extra_cells: start == goal but more than that cell is selected.
# - disconnected: the selected cells form more than one 4-connected component.
# - endpoint_degree: a selected endpoint has more than one selected neighbour.
# - interior_degree: a selected non-endpoint cell has more than two selected neighbours.
# The two degree flags record excess degree (branches and cycles). Degree deficits are
# not flagged separately: on a connected selection containing both endpoints they always
# come with an excess somewhere, and otherwise they are already explained by
# missing_endpoint or disconnected.
FAILURE_PRECEDENCE: tuple[str, ...] = (
    "empty_prediction",
    "wall_violation",
    "missing_endpoint",
    "start_equals_goal_extra_cells",
    "disconnected",
    "endpoint_degree",
    "interior_degree",
)

_NEIGHBOR_OFFSETS = ((-1, 0), (0, 1), (1, 0), (0, -1))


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
    failure_flags: tuple[str, ...] = ()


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
        for dr, dc in _NEIGHBOR_OFFSETS:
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


def _induced_degrees(selected: set[Coord], height: int, width: int) -> dict[Coord, int]:
    """Degree of every selected cell in the induced 4-neighbor subgraph."""
    degrees = {}
    for r, c in selected:
        degrees[(r, c)] = sum(
            1
            for dr, dc in _NEIGHBOR_OFFSETS
            if 0 <= r + dr < height and 0 <= c + dc < width and (r + dr, c + dc) in selected
        )
    return degrees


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

    selected: set[Coord] = {(int(r), int(c)) for r, c in np.argwhere(pred_grid)}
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
            failure_flags=("empty_prediction",),
        )

    num_components = _count_components(selected, height, width)
    endpoints_selected = start in selected and goal in selected

    # Permissive connectivity: all selected cells are traversable, endpoints are selected,
    # and goal is reachable from start within the predicted mask (still no BFS repair).
    goal_reachable = endpoints_selected and goal in _bfs_component(selected, start, height, width)
    permissive_connected = num_wall_violations == 0 and goal_reachable

    flags: set[str] = set()
    if num_wall_violations > 0:
        flags.add("wall_violation")
    if not endpoints_selected:
        flags.add("missing_endpoint")
    if num_components > 1:
        flags.add("disconnected")
    if start == goal:
        # Explicit handling of the degenerate start == goal case: only that cell may be selected.
        if num_selected > 1:
            flags.add("start_equals_goal_extra_cells")
    else:
        # A connected selection containing both distinct endpoints, with deg(endpoint) <= 1 and
        # deg(interior) <= 2, is exactly a simple start-goal path (deg 1 / deg 2 everywhere).
        degrees = _induced_degrees(selected, height, width)
        if any(degrees[cell] > 1 for cell in (start, goal) if cell in selected):
            flags.add("endpoint_degree")
        if any(deg > 2 for cell, deg in degrees.items() if cell != start and cell != goal):
            flags.add("interior_degree")

    failure_flags = tuple(flag for flag in FAILURE_PRECEDENCE if flag in flags)
    if failure_flags:
        return ValidationResult(
            strict_valid=False,
            optimal=False,
            permissive_connected=permissive_connected,
            predicted_length=None,
            optimal_length=optimal_length,
            length_ratio=None,
            failure_reason=failure_flags[0],
            num_selected=num_selected,
            num_wall_violations=num_wall_violations,
            num_components=num_components,
            failure_flags=failure_flags,
        )

    predicted_length = num_selected - 1
    if optimal_length is None:
        optimal = False
        length_ratio = None
    else:
        optimal = predicted_length == optimal_length
        if optimal_length > 0:
            length_ratio = predicted_length / optimal_length
        else:
            length_ratio = 1.0 if predicted_length == 0 else None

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
        failure_flags=(),
    )
