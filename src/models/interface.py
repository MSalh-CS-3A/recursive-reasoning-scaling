"""Shared model interface for maze path prediction (issue #13).

Every model maps wall/start/goal rasters to one logit per pixel and is called as::

    model(x)                            -> [B, 1, H, W]     logits at the model's default budget
    model(x, steps=T)                   -> [B, 1, H, W]     logits after T iterations
    model(x, steps=T, return_all=True)  -> [B, T, 1, H, W]  logits after 1, 2, ..., T iterations

Conventions:

- ``x`` is float32 ``[B, 3, H, W]`` with channels wall, start, goal. ``H`` and ``W`` are not fixed.
- Outputs are raw logits (before the sigmoid), floating point and finite.
- Index ``t - 1`` of the time axis holds the prediction after ``t`` applications of the iterated
  block. The readout of the initial state is not part of the sequence.
- ``steps=None`` uses the model's default budget (its training iteration count).
- A model that does not iterate ignores ``steps`` and returns a time axis of length 1 when
  ``return_all=True``.
- The logits after ``t`` iterations do not depend on the total budget: running ``T`` iterations
  and keeping index ``t - 1`` gives the same result as running ``t`` iterations. One forward pass
  at the largest budget therefore yields every smaller budget.

The interface does not prescribe an architecture or a loss. The training loop chooses which steps
of the sequence enter the loss.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ModelContractError(AssertionError):
    """Raised when a model does not follow the shared interface."""


def select_iterations(step_logits, iterations: Sequence[int]):
    """Keep the steps listed in ``iterations`` (1-based) from ``[B, T, 1, H, W]`` logits.

    Works on torch tensors and numpy arrays. Iteration ``t`` is read at index ``t - 1``, so
    ``select_iterations(seq, [1, 2, 4])`` returns ``seq[:, [0, 1, 3]]``. Pass the same list as
    ``iterations`` to ``evaluate_iterations`` so each step keeps its label.
    """
    if step_logits.ndim != 5:
        raise ValueError(f"Expected step logits of shape (B, T, 1, H, W), got {tuple(step_logits.shape)}")
    num_steps = step_logits.shape[1]
    labels = [int(t) for t in iterations]
    if not labels:
        raise ValueError("iterations must not be empty")
    if any(later <= earlier for earlier, later in zip(labels, labels[1:])):
        raise ValueError(f"iterations must be strictly increasing, got {labels}")
    if labels[0] < 1 or labels[-1] > num_steps:
        raise ValueError(f"iterations must lie in [1, {num_steps}], got {labels}")
    return step_logits[:, [t - 1 for t in labels]]


def _check_logits(name: str, logits, expected_shape: tuple[int, ...]) -> None:
    if not isinstance(logits, torch.Tensor):
        raise ModelContractError(f"{name} must be a torch.Tensor, got {type(logits).__name__}")
    if tuple(logits.shape) != expected_shape:
        raise ModelContractError(f"{name} has shape {tuple(logits.shape)}, expected {expected_shape}")
    if not logits.is_floating_point():
        raise ModelContractError(f"{name} must be floating point, got {logits.dtype}")
    if not torch.isfinite(logits).all():
        raise ModelContractError(f"{name} contains non-finite values")


def _check_close(name: str, actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> None:
    if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
        max_diff = (actual - expected).abs().max().item()
        raise ModelContractError(f"{name} (max abs difference {max_diff:.3g})")


def check_model_contract(
    model: nn.Module,
    x: torch.Tensor,
    steps: int,
    probe_steps: Sequence[int] | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> bool:
    """Check that ``model`` follows the shared interface on the batch ``x``.

    Runs in eval mode without gradients and restores the previous mode. Checks output shapes,
    dtype and finiteness, that the last step of ``return_all=True`` equals ``model(x, steps)``,
    and that running ``t`` iterations matches step ``t`` of the ``steps``-long sequence for each
    ``t`` in ``probe_steps`` (default: 1 and ``steps // 2``).

    Returns True for a model that iterates and False for one that returns a single step.
    Raises ModelContractError on the first violation.
    """
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"Expected x of shape (B, 3, H, W), got {tuple(x.shape)}")
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    steps = int(steps)
    batch, _, height, width = x.shape
    single_shape = (batch, 1, height, width)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _check_logits("model(x)", model(x), single_shape)
            final = model(x, steps=steps)
            _check_logits(f"model(x, steps={steps})", final, single_shape)
            sequence = model(x, steps=steps, return_all=True)
            if (
                not isinstance(sequence, torch.Tensor)
                or sequence.ndim != 5
                or sequence.shape[0] != batch
                or tuple(sequence.shape[2:]) != (1, height, width)
            ):
                shape = tuple(sequence.shape) if isinstance(sequence, torch.Tensor) else type(sequence).__name__
                raise ModelContractError(
                    f"model(x, steps={steps}, return_all=True) must have shape (B, T, 1, H, W), got {shape}"
                )
            num_steps = sequence.shape[1]
            if num_steps not in (steps, 1):
                raise ModelContractError(
                    f"return_all=True returned {num_steps} steps for steps={steps}; expected {steps} "
                    "(one per iteration, initial state excluded) or 1 for a model that does not iterate"
                )
            _check_logits("return_all=True output", sequence, (batch, num_steps, 1, height, width))
            _check_close(
                "Last step of return_all=True differs from model(x, steps)", sequence[:, -1], final, atol, rtol
            )

            iterative = num_steps == steps and steps > 1
            if not iterative:
                if steps > 1:
                    _check_close(
                        "A model returning a single step must ignore steps, but model(x) differs from "
                        f"model(x, steps={steps})",
                        model(x),
                        final,
                        atol,
                        rtol,
                    )
                return False

            probes = sorted({1, steps // 2} if probe_steps is None else {int(t) for t in probe_steps})
            for t in probes:
                if not 1 <= t < steps:
                    continue
                _check_close(
                    f"model(x, steps={t}) differs from step {t} of model(x, steps={steps}, return_all=True); "
                    "the logits after t iterations must not depend on the total budget",
                    model(x, steps=t),
                    sequence[:, t - 1],
                    atol,
                    rtol,
                )
            return True
    finally:
        model.train(was_training)
