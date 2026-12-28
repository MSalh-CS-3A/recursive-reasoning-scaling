"""Two-state recurrent CNN for iterative binary dense prediction."""

import torch
from torch import nn

from src.models.baseline import ResidualConvBlock


class MemoryCNN(nn.Module):
    """Separate a normalized workspace from a revisable scalar logit at each pixel.

    The same block, proposal and write gate apply at every step. Disabling the gate
    replaces the answer at each step while retaining the same parameter layout.
    """

    def __init__(self, in_channels: int = 3, hidden_channels: int = 64, default_steps: int = 8,
                 gated: bool = True) -> None:
        super().__init__()
        if min(in_channels, hidden_channels, default_steps) < 1:
            raise ValueError("Channel counts and default_steps must be positive")
        if not isinstance(gated, bool):
            raise ValueError("gated must be boolean")
        self.default_steps = default_steps
        self.gated = gated
        self.stem = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        self.block = ResidualConvBlock(hidden_channels, in_channels + 1)
        self.gain = nn.Parameter(torch.ones(1, hidden_channels, 1, 1))
        self.head = nn.Conv2d(hidden_channels, 2, 1)

    def step(self, x: torch.Tensor, h: torch.Tensor, answer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the updated workspace and answer logits without thresholding."""
        feedback = torch.tanh(answer * 0.5)
        h = self.block(h, torch.cat((x, feedback), dim=1))
        h = self.gain * h * torch.rsqrt(h.square().mean(dim=1, keepdim=True) + 1e-6)
        proposal, write = self.head(h).chunk(2, dim=1)
        if self.gated:
            return h, torch.lerp(answer, proposal, write.sigmoid())
        return h, proposal

    def forward(self, x: torch.Tensor, steps: int | None = None, return_all: bool = False) -> torch.Tensor:
        """Map [B,C,H,W] to raw logits [B,1,H,W] or a [B,T,1,H,W] trajectory."""
        steps = self.default_steps if steps is None else int(steps)
        if steps < 1:
            raise ValueError("steps must be positive")
        h = self.stem(x)
        answer = torch.zeros_like(h[:, :1])
        history = []
        for _ in range(steps):
            h, answer = self.step(x, h, answer)
            if return_all:
                history.append(answer)
        return torch.stack(history, dim=1) if return_all else answer
