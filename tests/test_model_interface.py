"""Tests for the shared model interface (issue #13).

The toy models below only exercise the interface; they are not candidate architectures.
"""

import numpy as np
import pytest
import torch
from torch import nn

from src.data.maze import generate_maze, path_mask, sample_endpoints, solve_bfs
from src.evaluation import evaluate_batch, evaluate_iterations
from src.models import ModelContractError, check_model_contract, select_iterations


class ToyIterative(nn.Module):
    """Weight-shared update h <- h + f(h, x) with a shared readout, default budget 8."""

    def __init__(self, hidden: int = 8, default_steps: int = 8):
        super().__init__()
        self.default_steps = default_steps
        self.encode = nn.Conv2d(3, hidden, 3, padding=1)
        self.update = nn.Conv2d(hidden + 3, hidden, 3, padding=1)
        self.readout = nn.Conv2d(hidden, 1, 1)

    def _scale(self, steps: int) -> float:
        return 1.0

    def forward(self, x, steps=None, return_all=False):
        steps = self.default_steps if steps is None else int(steps)
        h = self.encode(x)
        outputs = []
        for _ in range(steps):
            h = h + self._scale(steps) * torch.tanh(self.update(torch.cat([h, x], dim=1)))
            if return_all:
                outputs.append(self.readout(h))
        if return_all:
            return torch.stack(outputs, dim=1)
        return self.readout(h)


class ToyFeedforward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 1))

    def forward(self, x, steps=None, return_all=False):
        logits = self.net(x)
        return logits.unsqueeze(1) if return_all else logits


class BudgetDependent(ToyIterative):
    """Each update depends on the total budget, so a long run cannot be cut into shorter ones."""

    def _scale(self, steps: int) -> float:
        return 1.0 / steps


class IncludesInitialState(ToyIterative):
    """Off by one: the sequence also holds the readout of the initial state."""

    def forward(self, x, steps=None, return_all=False):
        if not return_all:
            return super().forward(x, steps)
        steps = self.default_steps if steps is None else int(steps)
        h0_logits = self.readout(self.encode(x))
        return torch.cat([h0_logits.unsqueeze(1), super().forward(x, steps, return_all=True)], dim=1)


class TimeFirst(ToyIterative):
    """Returns [T, B, 1, H, W] instead of [B, T, 1, H, W]."""

    def forward(self, x, steps=None, return_all=False):
        out = super().forward(x, steps, return_all)
        return out.transpose(0, 1) if return_all else out


class ReturnsProbabilities(ToyIterative):
    """The final output and the sequence disagree: sigmoid applied to one of them."""

    def forward(self, x, steps=None, return_all=False):
        out = super().forward(x, steps, return_all)
        return out if return_all else torch.sigmoid(out)


def _random_batch(size: int = 15, batch: int = 2) -> torch.Tensor:
    torch.manual_seed(0)
    return (torch.rand(batch, 3, size, size) > 0.5).float()


def _maze_batch(size: int = 15, count: int = 3):
    xs, ys, lengths = [], [], []
    for seed in range(count):
        walls = generate_maze(size, "wilson", seed)
        start, goal = sample_endpoints(size, seed + 100)
        solution = solve_bfs(walls, start, goal)
        x = np.zeros((3, size, size), dtype=np.float32)
        x[0] = walls
        x[1][start] = 1.0
        x[2][goal] = 1.0
        xs.append(x)
        ys.append(path_mask(size, solution.path)[None].astype(np.float32))
        lengths.append(len(solution.path) - 1)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), lengths


def test_iterative_model_follows_contract_at_several_sizes():
    torch.manual_seed(0)
    model = ToyIterative()
    for size in (15, 21):
        assert check_model_contract(model, _random_batch(size), steps=16, probe_steps=[1, 4, 8]) is True


def test_non_iterative_model_returns_one_step():
    torch.manual_seed(0)
    assert check_model_contract(ToyFeedforward(), _random_batch(), steps=8) is False


def test_contract_requires_two_steps_but_single_iteration_inference_is_valid():
    model = ToyIterative()
    x = _random_batch()
    with pytest.raises(ValueError, match="steps must be >= 2"):
        check_model_contract(model, x, steps=1)
    torch.testing.assert_close(model(x, steps=1), model(x, steps=1, return_all=True)[:, 0])


def test_feedforward_baseline_is_evaluated_once():
    model = ToyFeedforward().eval()
    x, y, lengths = _maze_batch()
    with torch.no_grad():
        logits = model(x)
        torch.testing.assert_close(model(x, steps=8, return_all=True), logits.unsqueeze(1))
    summary, records = evaluate_batch(x, y, logits, optimal_lengths=lengths)
    assert summary["n"] == len(records) == len(x)


def test_contract_restores_training_mode():
    model = ToyIterative()
    model.train()
    check_model_contract(model, _random_batch(), steps=4)
    assert model.training is True
    model.eval()
    check_model_contract(model, _random_batch(), steps=4)
    assert model.training is False


@pytest.mark.parametrize(
    ("model_cls", "message"),
    [
        (BudgetDependent, "must not depend on the total budget"),
        (IncludesInitialState, "initial state excluded"),
        (TimeFirst, "shape"),
        (ReturnsProbabilities, "Last step"),
    ],
)
def test_contract_detects_violations(model_cls, message):
    torch.manual_seed(0)
    with pytest.raises(ModelContractError, match=message):
        check_model_contract(model_cls(), _random_batch(), steps=8)


def test_select_iterations_reads_iteration_t_at_index_t_minus_1():
    # Step t holds the constant value t, so the selected values are the iteration labels.
    seq = torch.arange(1, 9, dtype=torch.float32).view(1, 8, 1, 1, 1).expand(2, 8, 1, 3, 3)
    picked = select_iterations(seq, [1, 2, 4, 8])
    assert picked.shape == (2, 4, 1, 3, 3)
    assert picked[0, :, 0, 0, 0].tolist() == [1.0, 2.0, 4.0, 8.0]
    assert select_iterations(seq.numpy(), [2, 8])[0, :, 0, 0, 0].tolist() == [2.0, 8.0]


@pytest.mark.parametrize("iterations", [[0, 1], [1, 9], [2, 2], [4, 2], []])
def test_select_iterations_rejects_invalid_labels(iterations):
    seq = torch.zeros(1, 8, 1, 3, 3)
    with pytest.raises(ValueError):
        select_iterations(seq, iterations)


def test_select_iterations_rejects_single_step_logits():
    with pytest.raises(ValueError, match="B, T, 1, H, W"):
        select_iterations(torch.zeros(1, 1, 3, 3), [1])


def test_one_forward_pass_feeds_the_budget_sweep():
    """A single 64-step pass gives every budget; the selected budgets keep their labels."""
    torch.manual_seed(0)
    model = ToyIterative().eval()
    x, y, lengths = _maze_batch()
    with torch.no_grad():
        seq = model(x, steps=64, return_all=True)
        assert seq.shape == (3, 64, 1, 15, 15)
        assert torch.allclose(model(x, steps=4), seq[:, 3], atol=1e-5)

    every_step = evaluate_iterations(x, y, seq, optimal_lengths=lengths)
    assert every_step["iterations"] == list(range(1, 65))

    budgets = [1, 2, 4, 8, 16, 32, 64]
    report = evaluate_iterations(
        x, y, select_iterations(seq, budgets), iterations=budgets, optimal_lengths=lengths, train_iterations=8
    )
    assert report["iterations"] == budgets
    assert [step["iteration"] for step in report["per_step"]] == budgets
    assert [tr["from_iteration"] for tr in report["transitions"]] == budgets[:-1]


@pytest.mark.parametrize("size", [15, 21, 31])
def test_recurrent_readouts_keep_gradients_for_intermediate_supervision(size):
    torch.manual_seed(0)
    model = ToyIterative()
    x, y, _ = _maze_batch(size)
    sequence = model(x, steps=4, return_all=True)
    assert sequence.shape == (len(x), 4, 1, size, size)
    for logits in sequence.unbind(dim=1):
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        gradient, = torch.autograd.grad(loss, model.update.weight, retain_graph=True)
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
