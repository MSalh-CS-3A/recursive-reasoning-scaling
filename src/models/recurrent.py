"""Weight-shared recurrent CNN (M1 / M2) matching docs/MODEL_INTERFACE.md and issue #20.

Reference architecture (C=64, default_steps=8, `update="residual"`, `state_norm="none"`):
- Linear 3x3 stem projection (3 -> C) to form h0 (no activation after stem).
- Single shared ResidualConvBlock: [h, x] -> concat(C+3) -> 3x3 conv -> ReLU -> 3x3 conv -> + h
  applied T times with weight sharing and input reinjection at every step.
- Single shared 1x1 readout head (C -> 1) producing raw logits per pixel.

Exact budgets on 15x15 grids for C=64, T=8:
- Parameters: 77,441
- Conv2d MACs (T=8): 136,224,000 (136.22M, matching M0-Compute).

Stability options for the extrapolation trials (the reference state grows by ~1.7x per step after
T_train, see PR #25):
- `state_norm="rms"` rescales the state after every update to unit root-mean-square over channels,
  separately at each pixel, with a learned gain per channel. It uses no spatial statistics, so it
  behaves the same on 15x15, 21x21 and 31x31 grids. It adds C parameters.
- `update="gru"` replaces the residual update by a convolutional GRU with input reinjection:
  z, r = sigmoid(W_zr [h, x]); h~ = tanh(W_h [r * h, x]); h' = (1 - z) * h + z * h~.
  Each new state is a convex combination of the previous state and a value in [-1, 1], so the state
  stays bounded at any number of steps. With C=52 it has 78,885 parameters (+1.9% vs M1) and
  17.37M MACs per step (+2.3%).
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.baseline import ResidualConvBlock

UPDATE_RULES = ("residual", "gru")
STATE_NORMS = ("none", "rms")


class ChannelRMSNorm(nn.Module):
    """Scale each pixel's state vector to unit RMS over channels, then apply a learned gain."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.gain = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gain * h * torch.rsqrt(h.pow(2).mean(dim=1, keepdim=True) + self.eps)


class ConvGRUCell(nn.Module):
    """Convolutional GRU update with input reinjection: h' = (1 - z) * h + z * tanh(W_h [r * h, x])."""

    def __init__(self, hidden_channels: int, in_channels: int = 3, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve spatial dimensions")
        padding = kernel_size // 2
        self.gates = nn.Conv2d(hidden_channels + in_channels, 2 * hidden_channels, kernel_size, padding=padding)
        self.candidate = nn.Conv2d(hidden_channels + in_channels, hidden_channels, kernel_size, padding=padding)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        update, reset = torch.sigmoid(self.gates(torch.cat([h, x], dim=1))).chunk(2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat([reset * h, x], dim=1)))
        return (1.0 - update) * h + update * candidate


class RecurrentMazeCNN(nn.Module):
    """Weight-shared recurrent CNN for M1 (final loss) and M2 (intermediate loss)."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        default_steps: int = 8,
        kernel_size: int = 3,
        block_layers: int = 2,
        reinject_input: bool = True,
        update: str = "residual",
        state_norm: str = "none",
    ) -> None:
        super().__init__()
        if default_steps < 1:
            raise ValueError(f"default_steps must be >= 1, got {default_steps}")
        if update not in UPDATE_RULES:
            raise ValueError(f"update must be one of {UPDATE_RULES}, got {update!r}")
        if state_norm not in STATE_NORMS:
            raise ValueError(f"state_norm must be one of {STATE_NORMS}, got {state_norm!r}")
        if update == "gru" and not reinject_input:
            raise ValueError("the GRU update always reinjects the input")
        padding = kernel_size // 2
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.default_steps = int(default_steps)
        self.kernel_size = kernel_size
        self.block_layers = block_layers
        self.reinject_input = reinject_input
        self.update = update
        self.state_norm = state_norm

        self.stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=padding)
        if update == "gru":
            self.block = ConvGRUCell(hidden_channels, in_channels=in_channels, kernel_size=kernel_size)
        else:
            self.block = ResidualConvBlock(
                hidden_channels=hidden_channels,
                in_channels=in_channels,
                kernel_size=kernel_size,
                num_layers=block_layers,
                reinject_input=reinject_input,
            )
        self.norm = ChannelRMSNorm(hidden_channels) if state_norm == "rms" else nn.Identity()
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def initial_state(self, x: torch.Tensor) -> torch.Tensor:
        """State h0 before the first iteration."""
        return self.stem(x)

    def step(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """One application of the shared update."""
        return self.norm(self.block(h, x))

    def unroll(self, x: torch.Tensor, h: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `steps` iterations from state `h`; return the readouts [B, steps, 1, H, W] and the last state."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        readouts = []
        for _ in range(int(steps)):
            h = self.step(h, x)
            readouts.append(self.head(h))
        return torch.stack(readouts, dim=1), h

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_all: bool = False,
    ) -> torch.Tensor:
        num_steps = self.default_steps if steps is None else int(steps)
        if num_steps < 1:
            raise ValueError(f"steps must be >= 1, got {num_steps}")
        h = self.initial_state(x)
        if not return_all:
            for _ in range(num_steps):
                h = self.step(h, x)
            return self.head(h)
        readouts, _ = self.unroll(x, h, num_steps)
        return readouts
