"""Synthetic timing workload for issue #1, independent of the maze predictors."""

import torch
from torch import nn


class BenchmarkRecurrentCNN(nn.Module):
    """Minimal weight-shared residual CNN for timing estimates.

    Follows the shared model interface (docs/MODEL_INTERFACE.md): ``model(x, steps=T)`` returns
    ``[B, 1, H, W]`` logits after ``T`` iterations and ``return_all=True`` returns
    ``[B, T, 1, H, W]``, one readout per iteration. ``default_steps`` is the budget used when
    ``steps`` is None.
    """

    def __init__(self, hidden_channels: int, in_channels: int = 3, default_steps: int = 8) -> None:
        super().__init__()
        self.default_steps = default_steps
        self.stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.block = nn.Sequential(
            nn.Conv2d(hidden_channels + in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, steps: int | None = None, return_all: bool = False) -> torch.Tensor:
        steps = self.default_steps if steps is None else int(steps)
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        h = torch.relu(self.stem(x))
        readouts = []
        for _ in range(steps):
            h = h + self.block(torch.cat([h, x], dim=1))
            if return_all:
                readouts.append(self.head(h))
        return torch.stack(readouts, dim=1) if return_all else self.head(h)
