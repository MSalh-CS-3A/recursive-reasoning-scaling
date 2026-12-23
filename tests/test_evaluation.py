"""Comprehensive unit tests for strict path validation and evaluation metrics (issue #3)."""

import numpy as np
import pytest
import torch

from src.data.maze import generate_maze, path_mask, sample_endpoints, solve_bfs
from src.evaluation import (
    binarize_logits,
    compute_pixel_metrics,
    evaluate_batch,
    evaluate_iterations,
    evaluate_sample,
    extract_endpoints,
    validate_predicted_mask,
)


def _open_grid_with_border(size: int = 7) -> np.ndarray:
    walls = np.zeros((size, size), dtype=bool)
    walls[0, :] = True
    walls[-1, :] = True
    walls[:, 0] = True
    walls[:, -1] = True
    return walls


def _mask_from_cells(size: int, cells: list[tuple[int, int]]) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    for r, c in cells:
        mask[r, c] = True
    return mask


def _make_sample_tensor(walls: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> torch.Tensor:
    size = walls.shape[0]
    x = np.zeros((3, size, size), dtype=np.float32)
    x[0] = walls.astype(np.float32)
    x[1, start[0], start[1]] = 1.0
    x[2, goal[0], goal[1]] = 1.0
    return torch.from_numpy(x)


def test_valid_optimal_path():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)
    pred = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    res = validate_predicted_mask(walls, start, goal, pred, optimal_length=4)
    assert res.strict_valid is True
    assert res.optimal is True
    assert res.permissive_connected is True
    assert res.predicted_length == 4
    assert res.length_ratio == pytest.approx(1.0)
    assert res.failure_reason is None
    assert res.num_wall_violations == 0
    assert res.num_components == 1


def test_valid_non_optimal_path_on_cyclic_grid():
    """Distinguish strict_valid from optimal and check length_ratio > 1."""
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)
    # Valid simple detour of length 8 instead of shortest length 4.
    detour = [
        (1, 1), (2, 1), (3, 1),
        (3, 2), (3, 3), (3, 4), (3, 5),
        (2, 5), (1, 5),
    ]
    pred = _mask_from_cells(7, detour)
    res = validate_predicted_mask(walls, start, goal, pred, optimal_length=4)
    assert res.strict_valid is True
    assert res.optimal is False
    assert res.predicted_length == 8
    assert res.length_ratio == pytest.approx(2.0)
    assert res.failure_reason is None


def test_wall_violation_rejected():
    walls = _open_grid_with_border(7)
    walls[1, 3] = True
    start, goal = (1, 1), (1, 5)
    pred = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    res = validate_predicted_mask(walls, start, goal, pred, optimal_length=4)
    assert res.strict_valid is False
    assert res.optimal is False
    assert res.permissive_connected is False
    assert res.failure_reason == "wall_violation"
    assert res.num_wall_violations == 1


def test_missing_endpoints_and_empty_prediction():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)

    empty = np.zeros((7, 7), dtype=bool)
    res_empty = validate_predicted_mask(walls, start, goal, empty, optimal_length=4)
    assert res_empty.strict_valid is False
    assert res_empty.failure_reason == "empty_prediction"

    missing_start = _mask_from_cells(7, [(1, 2), (1, 3), (1, 4), (1, 5)])
    res_start = validate_predicted_mask(walls, start, goal, missing_start, optimal_length=4)
    assert res_start.strict_valid is False
    assert res_start.failure_reason == "missing_endpoint"

    missing_goal = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4)])
    res_goal = validate_predicted_mask(walls, start, goal, missing_goal, optimal_length=4)
    assert res_goal.strict_valid is False
    assert res_goal.failure_reason == "missing_endpoint"


def test_start_equals_goal_explicit_handling():
    walls = _open_grid_with_border(7)
    start = goal = (3, 3)

    single = _mask_from_cells(7, [(3, 3)])
    res_ok = validate_predicted_mask(walls, start, goal, single, optimal_length=0)
    assert res_ok.strict_valid is True
    assert res_ok.optimal is True
    assert res_ok.predicted_length == 0
    assert res_ok.length_ratio == pytest.approx(1.0)

    extra = _mask_from_cells(7, [(3, 3), (3, 4)])
    res_bad = validate_predicted_mask(walls, start, goal, extra, optimal_length=0)
    assert res_bad.strict_valid is False
    assert res_bad.permissive_connected is True
    assert res_bad.failure_reason == "start_equals_goal_extra_cells"


def test_extra_branches_rejected_strictly():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)

    # Interior T-branch at (1, 3) -> (2, 3)
    interior_branch = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (2, 3), (1, 4), (1, 5)])
    res_int = validate_predicted_mask(walls, start, goal, interior_branch, optimal_length=4)
    assert res_int.strict_valid is False
    assert res_int.permissive_connected is True
    assert res_int.failure_reason == "interior_degree"

    # Extra branch attached to start endpoint: (1, 1) -> (2, 1)
    endpoint_branch = _mask_from_cells(7, [(2, 1), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    res_end = validate_predicted_mask(walls, start, goal, endpoint_branch, optimal_length=4)
    assert res_end.strict_valid is False
    assert res_end.permissive_connected is True
    assert res_end.failure_reason == "endpoint_degree"


def test_cycles_rejected_strictly():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)

    # 2x2 cycle attached in the middle of the path
    attached_cycle = _mask_from_cells(
        7, [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (1, 4), (1, 5)]
    )
    res_attached = validate_predicted_mask(walls, start, goal, attached_cycle, optimal_length=4)
    assert res_attached.strict_valid is False
    assert res_attached.permissive_connected is True
    assert res_attached.failure_reason == "interior_degree"

    # Pure cycle containing both start and goal (every node has degree 2)
    pure_cycle = _mask_from_cells(
        7,
        [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (2, 4), (2, 3), (2, 2), (2, 1)],
    )
    res_cycle = validate_predicted_mask(walls, start, goal, pure_cycle, optimal_length=4)
    assert res_cycle.strict_valid is False
    assert res_cycle.permissive_connected is True
    assert res_cycle.failure_reason == "endpoint_degree"


def test_disconnected_components_and_no_bfs_repair():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)

    # Valid path PLUS a disconnected stray cell at (5, 5)
    stray = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (5, 5)])
    res_stray = validate_predicted_mask(walls, start, goal, stray, optimal_length=4)
    assert res_stray.strict_valid is False
    assert res_stray.permissive_connected is True
    assert res_stray.num_components == 2
    assert res_stray.failure_reason == "disconnected"

    # Broken path with a 1-cell gap at (1, 3): MUST NOT be repaired by BFS
    broken = _mask_from_cells(7, [(1, 1), (1, 2), (1, 4), (1, 5)])
    res_broken = validate_predicted_mask(walls, start, goal, broken, optimal_length=4)
    assert res_broken.strict_valid is False
    assert res_broken.permissive_connected is False
    assert res_broken.num_components == 2
    assert res_broken.failure_reason == "disconnected"


def test_real_wilson_mazes_exact_and_corrupted():
    for seed in (10, 20, 30):
        walls = generate_maze(15, "wilson", seed)
        start, goal = sample_endpoints(15, seed + 100)
        sol = solve_bfs(walls, start, goal)
        gt_mask = path_mask(15, sol.path)

        x = _make_sample_tensor(walls, start, goal)
        y = torch.from_numpy(gt_mask.astype(np.float32)).unsqueeze(0)
        perfect_logits = torch.where(y > 0.5, torch.tensor(5.0), torch.tensor(-5.0))

        rec = evaluate_sample(x, y, perfect_logits)
        assert rec["strict_valid"] is True
        assert rec["optimal"] is True
        assert rec["exact_match"] is True
        assert rec["iou"] == pytest.approx(1.0)
        assert rec["length_ratio"] == pytest.approx(1.0)

        # Corrupt one interior path cell -> must fail strictly without repair
        if len(sol.path) > 2:
            corrupted = perfect_logits.clone()
            mid_r, mid_c = sol.path[len(sol.path) // 2]
            corrupted[0, mid_r, mid_c] = -5.0
            rec_bad = evaluate_sample(x, y, corrupted)
            assert rec_bad["strict_valid"] is False
            assert rec_bad["optimal"] is False
            assert rec_bad["exact_match"] is False


def test_batch_metrics_and_thresholding():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)
    gt = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    x_single = _make_sample_tensor(walls, start, goal)
    y_single = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)

    # Sample 0: exact optimal; Sample 1: valid detour (length 8 vs 4); Sample 2: wall violation
    detour = _mask_from_cells(
        7, [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (2, 5), (1, 5)]
    )
    wall_bad = gt.copy()
    wall_bad[0, 0] = True

    def to_logits(mask: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.where(mask, 2.0, -2.0).astype(np.float32)).unsqueeze(0)

    x_batch = torch.stack([x_single, x_single, x_single])
    y_batch = torch.stack([y_single, y_single, y_single])
    logits_batch = torch.stack([to_logits(gt), to_logits(detour), to_logits(wall_bad)])

    summary, records = evaluate_batch(x_batch, y_batch, logits_batch)
    assert len(records) == 3
    assert summary["n"] == 3
    assert summary["strict_solve_rate"] == pytest.approx(2 / 3)
    assert summary["optimal_solve_rate"] == pytest.approx(1 / 3)
    assert summary["exact_match_rate"] == pytest.approx(1 / 3)
    assert summary["wall_violation_rate"] == pytest.approx(1 / 3)
    assert summary["mean_length_ratio"] == pytest.approx(1.5)
    # The stray corner wall cell is both a wall violation and a second component;
    # flags are counted independently, the primary reason follows the fixed precedence.
    assert records[2]["failure_flags"] == ["wall_violation", "disconnected"]
    assert summary["failure_counts"] == {"disconnected": 1, "wall_violation": 1}
    assert summary["primary_failure_counts"] == {"wall_violation": 1}

    # Selection rule is logit >= threshold, i.e. sigmoid(logit) >= 0.5 at the default threshold
    assert binarize_logits(np.array([-0.1, 0.0, 0.1]), logit_threshold=0.0).tolist() == [False, True, True]
    assert compute_pixel_metrics(gt, gt)["iou"] == pytest.approx(1.0)


def test_evaluate_iterations_tracks_first_success_and_overthinking():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)
    gt = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    broken = _mask_from_cells(7, [(1, 1), (1, 2), (1, 4), (1, 5)])

    x_single = _make_sample_tensor(walls, start, goal)
    y_single = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
    ok_logits = torch.from_numpy(np.where(gt, 3.0, -3.0).astype(np.float32)).unsqueeze(0)
    bad_logits = torch.from_numpy(np.where(broken, 3.0, -3.0).astype(np.float32)).unsqueeze(0)

    # Batch of 2 examples over iterations [1, 2, 4]:
    # Example 0: bad -> ok -> bad (solves at iter 2, then overthinks at iter 4!)
    # Example 1: bad -> bad -> ok (solves at iter 4, stays solved)
    x_batch = torch.stack([x_single, x_single])
    y_batch = torch.stack([y_single, y_single])
    step_logits = torch.stack([
        torch.stack([bad_logits, ok_logits, bad_logits]),
        torch.stack([bad_logits, bad_logits, ok_logits]),
    ])

    report = evaluate_iterations(x_batch, y_batch, step_logits, iterations=[1, 2, 4])
    assert report["first_optimal_success"] == [2, 4]
    assert report["first_strict_success"] == [2, 4]
    assert report["ever_strict_rate"] == pytest.approx(1.0)
    assert report["final_strict_rate"] == pytest.approx(0.5)
    assert report["total_correct_to_incorrect_transitions"] == 1
    assert "overthinking_from_train" not in report
    # 1 -> 2: nothing solved at iteration 1, so the conditional rate is undefined
    assert report["transitions"][0]["solved_at_from"] == 0
    assert report["transitions"][0]["regression_rate"] is None
    assert report["transitions"][1]["from_iteration"] == 2
    assert report["transitions"][1]["to_iteration"] == 4
    assert report["transitions"][1]["solved_at_from"] == 1
    assert report["transitions"][1]["correct_to_incorrect"] == 1
    assert report["transitions"][1]["incorrect_to_correct"] == 1
    assert report["transitions"][1]["regression_rate"] == pytest.approx(1.0)


def _iteration_batch(outcomes: list[list[bool]]):
    """Build (x, y, step_logits) on one 7x7 maze; outcomes[i][t] says if example i is solved at step t."""
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)
    gt = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    broken = _mask_from_cells(7, [(1, 1), (1, 2), (1, 4), (1, 5)])
    ok_logits = torch.from_numpy(np.where(gt, 3.0, -3.0).astype(np.float32)).unsqueeze(0)
    bad_logits = torch.from_numpy(np.where(broken, 3.0, -3.0).astype(np.float32)).unsqueeze(0)

    x_single = _make_sample_tensor(walls, start, goal)
    y_single = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
    x_batch = torch.stack([x_single] * len(outcomes))
    y_batch = torch.stack([y_single] * len(outcomes))
    step_logits = torch.stack([
        torch.stack([ok_logits if solved else bad_logits for solved in row]) for row in outcomes
    ])
    return x_batch, y_batch, step_logits


def test_overthinking_rate_is_conditional_on_examples_solved_at_first_budget():
    # Same number of losses (1 of 5 examples) but different numbers of solved examples at T=8.
    few_solved = [[True, False], [True, True], [False, False], [False, False], [False, False]]
    many_solved = [[True, False], [True, True], [True, True], [True, True], [False, False]]

    few = evaluate_iterations(*_iteration_batch(few_solved), iterations=[8, 16])["transitions"][0]
    many = evaluate_iterations(*_iteration_batch(many_solved), iterations=[8, 16])["transitions"][0]

    assert few["correct_to_incorrect"] == many["correct_to_incorrect"] == 1
    assert few["solved_at_from"] == 2
    assert few["regression_rate"] == pytest.approx(1 / 2)
    assert many["solved_at_from"] == 4
    assert many["regression_rate"] == pytest.approx(1 / 4)


def test_overthinking_from_train_ignores_solutions_lost_before_train_budget():
    # Example 0 is solved only before the training budget; example 1 is solved at T_train and lost later.
    outcomes = [[True, False, False], [False, True, False], [False, False, True]]
    report = evaluate_iterations(*_iteration_batch(outcomes), iterations=[4, 8, 16], train_iterations=8)

    assert report["train_iterations"] == 8
    assert report["ever_strict_rate"] == pytest.approx(1.0)
    assert report["final_strict_rate"] == pytest.approx(1 / 3)
    # Consecutive transitions still show the 4 -> 8 loss as a diagnostic...
    assert report["transitions"][0]["correct_to_incorrect"] == 1
    # ...but overthinking anchored at T_train only counts example 1.
    assert len(report["overthinking_from_train"]) == 1
    anchored = report["overthinking_from_train"][0]
    assert (anchored["from_iteration"], anchored["to_iteration"]) == (8, 16)
    assert anchored["solved_at_from"] == 1
    assert anchored["correct_to_incorrect"] == 1
    assert anchored["incorrect_to_correct"] == 1
    assert anchored["regression_rate"] == pytest.approx(1.0)


def test_evaluate_iterations_rejects_invalid_iteration_labels():
    x_batch, y_batch, step_logits = _iteration_batch([[False, True, True]])
    with pytest.raises(ValueError):
        evaluate_iterations(x_batch, y_batch, step_logits, iterations=[4, 8, 16], train_iterations=6)
    with pytest.raises(ValueError):
        evaluate_iterations(x_batch, y_batch, step_logits, iterations=[1, 4, 2])


def test_failure_flags_are_reported_independently():
    walls = _open_grid_with_border(7)
    start, goal = (1, 1), (1, 5)

    # A gap alone is a disconnection only: degree deficits next to the gap are not extra flags.
    gap = _mask_from_cells(7, [(1, 1), (1, 2), (1, 4), (1, 5)])
    res_gap = validate_predicted_mask(walls, start, goal, gap, optimal_length=4)
    assert res_gap.failure_flags == ("disconnected",)

    # Gap plus a wall cell on the path: both problems are reported.
    walls_on_path = walls.copy()
    walls_on_path[1, 4] = True
    res_both = validate_predicted_mask(walls_on_path, start, goal, gap, optimal_length=4)
    assert res_both.failure_flags == ("wall_violation", "disconnected")
    assert res_both.failure_reason == "wall_violation"

    # Missing goal plus a branch: both are reported, the branch is still detected.
    branch_no_goal = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (2, 3), (1, 4)])
    res_branch = validate_predicted_mask(walls, start, goal, branch_no_goal, optimal_length=4)
    assert res_branch.failure_flags == ("missing_endpoint", "interior_degree")
    assert res_branch.failure_reason == "missing_endpoint"

    # A valid path carries no flag.
    path = _mask_from_cells(7, [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)])
    assert validate_predicted_mask(walls, start, goal, path, optimal_length=4).failure_flags == ()


def test_probability_threshold_maps_to_logit_threshold():
    tau = 0.7
    logit_tau = float(np.log(tau / (1 - tau)))
    # sigmoid(z) >= tau  <=>  z >= log(tau / (1 - tau)); a logit exactly at the threshold is selected.
    logits = np.array([-1.0, 0.0, logit_tau - 1e-6, logit_tau, 2.0])
    assert binarize_logits(logits, logit_threshold=logit_tau).tolist() == [False, False, False, True, True]


def test_extract_endpoints_rejects_invalid_masks():
    bad_x = np.zeros((3, 5, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        extract_endpoints(bad_x)
