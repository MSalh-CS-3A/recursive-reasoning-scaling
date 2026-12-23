from dataclasses import replace
from heapq import heappop, heappush

import numpy as np
import pytest

from src.data.maze import (
    GENERATORS,
    features,
    generate_maze,
    path_mask,
    sample_endpoints,
    solve_bfs,
    validate_perfect_maze,
)


def dijkstra_reference(walls, start):
    """Independent heap-based shortest-path reference for the unweighted raster."""
    distances = {start: 0}
    queue = [(0, start)]
    while queue:
        distance, (r, c) = heappop(queue)
        if distance != distances[r, c]:
            continue
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if walls[nr, nc]:  # generated mazes have a closed boundary
                continue
            if distance + 1 < distances.get((nr, nc), float("inf")):
                distances[nr, nc] = distance + 1
                heappush(queue, (distance + 1, (nr, nc)))
    return distances


@pytest.mark.parametrize("generator", GENERATORS)
@pytest.mark.parametrize("size", (5, 9, 15, 21, 31))
@pytest.mark.parametrize("seed", (42, 123, 456))
def test_generated_tree_and_bfs_against_dijkstra(generator, size, seed):
    walls = generate_maze(size, generator, seed)
    assert np.array_equal(walls, generate_maze(size, generator, seed))
    start, goal = sample_endpoints(size, seed + 1)
    assert start != goal
    solution = solve_bfs(walls, start, goal)
    validate_perfect_maze(walls, solution, start, goal)
    reference = dijkstra_reference(walls, start)
    assert solution.distances == reference
    assert solution.length == reference[goal]
    assert solution.work == sum(distance < reference[goal] for distance in reference.values())
    assert solution.extra == solution.work - solution.length
    assert path_mask(size, solution.path).sum() == solution.length + 1


def test_exploration_excludes_ties_and_is_directed():
    walls = np.ones((7, 7), dtype=bool)
    for cell in [(1, c) for c in range(1, 6)] + [(2, 2), (3, 2), (4, 2)]:
        walls[cell] = False
    solution = solve_bfs(walls, (1, 1), (1, 5))
    assert solution.length == 4
    assert solution.distances[4, 2] == solution.length  # same layer as the goal
    assert (solution.work, solution.extra) == (6, 2)
    assert features(walls, solution)["path_junctions"] == 1
    reverse = solve_bfs(walls, (1, 5), (1, 1))
    assert reverse.length == 4
    assert reverse.extra == 0


def test_unreachable_and_invalid_endpoints():
    walls = np.ones((5, 5), dtype=bool)
    walls[1, 1] = walls[3, 3] = False
    with pytest.raises(ValueError, match="unreachable"):
        solve_bfs(walls, (1, 1), (3, 3))
    with pytest.raises(ValueError, match="distinct"):
        solve_bfs(walls, (1, 1), (1, 1))
    with pytest.raises(ValueError, match="Invalid endpoint"):
        solve_bfs(walls, (1, 1), (2, 2))


def test_invalid_generation_parameters():
    with pytest.raises(ValueError, match="odd"):
        generate_maze(10, "dfs", 42)
    with pytest.raises(ValueError, match="Unknown"):
        generate_maze(9, "unknown", 42)


def test_validator_rejects_wrong_path_and_broken_maze():
    walls = generate_maze(9, "dfs", 42)
    start, goal = sample_endpoints(9, 123)
    solution = solve_bfs(walls, start, goal)
    reversed_path = replace(solution, path=tuple(reversed(solution.path)))
    with pytest.raises(ValueError, match="endpoints"):
        validate_perfect_maze(walls, reversed_path, start, goal)
    broken = walls.copy()
    broken[solution.path[1]] = True
    with pytest.raises(ValueError, match="spanning tree"):
        validate_perfect_maze(broken, solution, start, goal)
