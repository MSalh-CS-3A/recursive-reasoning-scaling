"""Weight-shared recurrent residual CNN (M1 / M2) matching docs/MODEL_INTERFACE.md and issue #20.

Architecture (C=64, default_steps=8):
- Linear 3x3 stem projection (3 -> C) to form h0 (no activation after stem).
- Single shared ResidualConvBlock: [h, x] -> concat(C+3) -> 3x3 conv -> ReLU -> 3x3 conv -> + h
  applied T times with weight sharing and input reinjection at every step.
- Single shared 1x1 readout head (C -> 1) producing raw logits per pixel.

Exact budgets on 15x15 grids for C=64, T=8:
- Parameters: 77,441
- Conv2d MACs (T=8): 136,224,000 (136.22M, matching M0-Compute).
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.baseline import ResidualConvBlock


class RecurrentMazeCNN(nn.Module):
    """Weight-shared recurrent residual CNN for M1 (final loss) and M2 (intermediate loss)."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        default_steps: int = 8,
        kernel_size: int = 3,
        block_layers: int = 2,
        reinject_input: bool = True,
    ) -> None:
        super().__init__()
        if default_steps < 1:
            raise ValueError(f"default_steps must be >= 1, got {default_steps}")
        padding = kernel_size // 2
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.default_steps = int(default_steps)
        self.kernel_size = kernel_size
        self.block_layers = block_layers
        self.reinject_input = reinject_input

        self.stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=padding)
        self.block = ResidualConvBlock(
            hidden_channels=hidden_channels,
            in_channels=in_channels,
            kernel_size=kernel_size,
            num_layers=block_layers,
            reinject_input=reinject_input,
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_all: bool = False,
    ) -> torch.Tensor:
        num_steps = self.default_steps if steps is None else int(steps)
        if num_steps < 1:
            raise ValueError(f"steps must be >= 1, got {num_steps}")
        h = self.stem(x)
        if not return_all:
            for _ in range(num_steps):
                h = self.block(h, x)
            return self.head(h)

        readouts = []
        for _ in range(num_steps):
            h = self.block(h, x)
            readouts.append(self.head(h))
        return torch.stack(readouts, dim=1)
