"""Synthetic timing workload for issue #1, independent of the maze predictors."""

import torch
from torch import nn


class BenchmarkRecurrentCNN(nn.Module):
    """Minimal weight-shared residual CNN matching the protocol shape for timing estimates."""

    def __init__(self, hidden_channels: int, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.block = nn.Sequential(
            nn.Conv2d(hidden_channels + in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, iterations: int) -> torch.Tensor:
        h = torch.relu(self.stem(x))
        for _ in range(iterations):
            h = h + self.block(torch.cat([h, x], dim=1))
        return self.head(h)
