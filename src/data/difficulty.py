"""Orientation-invariant maze descriptors for alternative solving strategies."""

from src.data.maze import MazeSolution


def symmetric_difficulty(forward: MazeSolution, reverse: MazeSolution) -> dict[str, int]:
    """Compute exact metrics from the two BFS distance maps of a perfect maze.

    E_min is the extra work of the more favorable one-sided BFS. D is the
    maximum graph distance to the solution, equal to the number of synchronous
    leaf-removal rounds when the endpoints are protected. E_bi counts off-route
    cells in the strict distance layers of a balanced two-sided BFS before its
    fronts meet (for the even-length routes in this dataset).
    """
    if forward.path != tuple(reversed(reverse.path)):
        raise ValueError("Expected opposite traversals of the unique optimal route")
    if forward.distances.keys() != reverse.distances.keys():
        raise ValueError("BFS traversals must cover the same component")
    length = forward.length
    es, eg = forward.extra, reverse.extra
    path = set(forward.path)
    half = (length + 1) // 2
    depth = max((ds + reverse.distances[v] - length) // 2 for v, ds in forward.distances.items())
    bidirectional = sum(min(ds, reverse.distances[v]) < half
                        for v, ds in forward.distances.items() if v not in path)
    return {"E_sg": es, "E_gs": eg, "W_gs": reverse.work, "E_min": min(es, eg),
            "E_max": max(es, eg), "E_bi": bidirectional, "D": depth, "half_L": half}
