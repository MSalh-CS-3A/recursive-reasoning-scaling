"""Perfect mazes on a raster grid, exact shortest paths and difficulty metrics."""

from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Iterator

import numpy as np

Coord = tuple[int, int]
Edge = tuple[Coord, Coord]
GENERATORS = ("dfs", "prim", "wilson")
DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def neighbors(cell: Coord, size: int) -> Iterator[Coord]:
    row, col = cell
    for dr, dc in DIRECTIONS:
        nr, nc = row + dr, col + dc
        if 0 <= nr < size and 0 <= nc < size:
            yield nr, nc


def logical_cells(size: int) -> list[Coord]:
    if size < 5 or size % 2 == 0:
        raise ValueError("Raster size must be odd and at least 5")
    return [(r, c) for r in range(1, size - 1, 2) for c in range(1, size - 1, 2)]


def _dfs(cells: list[Coord], adjacency: dict[Coord, list[Coord]], rng: Random) -> list[Edge]:
    root = rng.choice(cells)
    visited = {root}
    stack = [root]
    edges = []
    while stack:
        current = stack[-1]
        choices = [cell for cell in adjacency[current] if cell not in visited]
        if not choices:
            stack.pop()
            continue
        child = rng.choice(choices)
        edges.append((current, child))
        visited.add(child)
        stack.append(child)
    return edges


def _prim(cells: list[Coord], adjacency: dict[Coord, list[Coord]], rng: Random) -> list[Edge]:
    root = rng.choice(cells)
    visited = {root}
    frontier = [(root, child) for child in adjacency[root]]
    edges = []
    while frontier:
        index = rng.randrange(len(frontier))
        frontier[index], frontier[-1] = frontier[-1], frontier[index]
        parent, child = frontier.pop()
        if child in visited:
            continue
        edges.append((parent, child))
        visited.add(child)
        frontier.extend((child, cell) for cell in adjacency[child] if cell not in visited)
    return edges


def _wilson(cells: list[Coord], adjacency: dict[Coord, list[Coord]], rng: Random) -> list[Edge]:
    # Loop-erased random walks into the existing tree yield a uniform spanning tree.
    visited = {rng.choice(cells)}
    edges = []
    for start in cells:
        if start in visited:
            continue
        walk = [start]
        positions = {start: 0}
        while walk[-1] not in visited:
            child = rng.choice(adjacency[walk[-1]])
            if child in positions:
                cut = positions[child] + 1
                for cell in walk[cut:]:
                    del positions[cell]
                del walk[cut:]
            else:
                positions[child] = len(walk)
                walk.append(child)
        edges.extend(zip(walk, walk[1:]))
        visited.update(walk)
    return edges


def generate_maze(size: int, generator: str, seed: int) -> np.ndarray:
    """Return a boolean wall raster (True = wall), with a closed boundary."""
    cells = logical_cells(size)
    cell_set = set(cells)
    adjacency = {
        (r, c): [(r + 2 * dr, c + 2 * dc) for dr, dc in DIRECTIONS
                 if (r + 2 * dr, c + 2 * dc) in cell_set]
        for r, c in cells
    }
    algorithms = {"dfs": _dfs, "prim": _prim, "wilson": _wilson}
    if generator not in algorithms:
        raise ValueError(f"Unknown maze generator: {generator}")
    edges = algorithms[generator](cells, adjacency, Random(seed))
    walls = np.ones((size, size), dtype=bool)
    for cell in cells:
        walls[cell] = False
    for (r1, c1), (r2, c2) in edges:
        walls[(r1 + r2) // 2, (c1 + c2) // 2] = False
    return walls


def sample_endpoints(size: int, seed: int) -> tuple[Coord, Coord]:
    """Sample an ordered pair of distinct logical cells uniformly."""
    start, goal = Random(seed).sample(logical_cells(size), 2)
    return start, goal


@dataclass(frozen=True)
class MazeSolution:
    path: tuple[Coord, ...]
    distances: dict[Coord, int]

    @property
    def length(self) -> int:
        return len(self.path) - 1

    @property
    def work(self) -> int:
        return sum(distance < self.length for distance in self.distances.values())

    @property
    def extra(self) -> int:
        return self.work - self.length


def solve_bfs(walls: np.ndarray, start: Coord, goal: Coord) -> MazeSolution:
    """Compute all reachable distances and reconstruct one shortest path."""
    if walls.ndim != 2 or walls.shape[0] != walls.shape[1]:
        raise ValueError("Expected a square wall raster")
    size = walls.shape[0]
    for cell in (start, goal):
        if not all(0 <= value < size for value in cell) or walls[cell]:
            raise ValueError(f"Invalid endpoint: {cell}")
    if start == goal:
        raise ValueError("Endpoints must be distinct")
    distances = {start: 0}
    parents = {}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        for next_cell in neighbors(cell, size):
            if walls[next_cell] or next_cell in distances:
                continue
            distances[next_cell] = distances[cell] + 1
            parents[next_cell] = cell
            queue.append(next_cell)
    if goal not in distances:
        raise ValueError("Goal is unreachable")
    path = [goal]
    while path[-1] != start:
        path.append(parents[path[-1]])
    return MazeSolution(tuple(reversed(path)), distances)


def validate_perfect_maze(walls: np.ndarray, solution: MazeSolution, start: Coord, goal: Coord) -> None:
    """Raise if generation or path reconstruction violates the experiment contract."""
    size = walls.shape[0]
    free = ~walls
    count = int(free.sum())
    adjacency_edges = int((free[1:] & free[:-1]).sum() + (free[:, 1:] & free[:, :-1]).sum())
    expected_count = 2 * ((size - 1) // 2) ** 2 - 1
    if (not walls[0].all() or not walls[-1].all()
            or not walls[:, 0].all() or not walls[:, -1].all()
            or walls[1:-1:2, 1:-1:2].any() or not walls[::2, ::2].all()
            or count != expected_count or len(solution.distances) != count
            or adjacency_edges != count - 1):
        raise ValueError("Generated maze is not a connected spanning tree with a closed border")
    path = solution.path
    if path[0] != start or path[-1] != goal or len(set(path)) != len(path):
        raise ValueError("Invalid path endpoints or repeated cells")
    if any(walls[cell] for cell in path) or any(
        sum(abs(a - b) for a, b in zip(first, second)) != 1
        for first, second in zip(path, path[1:])
    ):
        raise ValueError("Path crosses a wall or takes a nonadjacent step")
    if any(solution.distances[cell] != index for index, cell in enumerate(path)):
        raise ValueError("Path does not follow BFS distance layers")
    if not 0 <= solution.extra <= count - solution.length - 1:
        raise ValueError("Exploration cost outside its feasible range")


def path_mask(size: int, path: tuple[Coord, ...]) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    for cell in path:
        mask[cell] = True
    return mask


def features(walls: np.ndarray, solution: MazeSolution) -> dict[str, int | float]:
    size = walls.shape[0]
    start, goal = solution.path[0], solution.path[-1]
    degrees = {
        cell: sum(not walls[other] for other in neighbors(cell, size))
        for cell in solution.distances
    }
    moves = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(solution.path, solution.path[1:])]
    manhattan = sum(abs(a - b) for a, b in zip(start, goal))
    return {
        "L": solution.length,
        "W": solution.work,
        "E": solution.extra,
        "free_cells": len(degrees),
        "manhattan": manhattan,
        "detour_ratio": solution.length / manhattan,
        "turns": sum(a != b for a, b in zip(moves, moves[1:])),
        "path_junctions": sum(degrees[cell] >= 3 for cell in solution.path[1:-1]),
        "dead_ends": sum(degree == 1 for degree in degrees.values()),
        "start_degree": degrees[start],
        "goal_degree": degrees[goal],
    }
