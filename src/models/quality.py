"""Learned evaluation head (M4): is the current whole answer exactly right?"""

import torch
from torch import nn

# (reads the solver state, spatial pooling). A CPU pilot on fresh in-distribution mazes chose the main head.
VARIANTS = {"mask_max": (False, "max"), "mask_mean": (False, "mean"), "state_max": (True, "max"), "state_mean": (True, "mean")}
MAIN_HEAD = "mask_max"


class QualityHead(nn.Module):
    """Score one answer from the maze, its probabilities and, optionally, the solver state.

    Two 3x3 convolutions, a spatial pooling and a linear layer give one logit per maze: 5,825 parameters
    for the maze and mask, 24,257 with a 64-channel state. The state of M2 grows at every step, so it is
    divided by its root mean square per maze. The head never sees the target or the step number.

    Max pooling suits this target. In a maze without cycles, a mask is the exact path if and only if it
    avoids walls, the start and goal each have one neighbor in the mask and every other cell has two.
    Each condition is visible in a 3x3 window, so one local violation is enough to reject the answer.
    The head receives none of these rules and has to learn them from exact/wrong labels.
    """

    def __init__(self, state_channels: int = 64, use_state: bool = False, pool: str = "max"):
        super().__init__()
        if pool not in {"mean", "max"}:
            raise ValueError("pool must be mean or max")
        self.use_state, self.pool = use_state, pool
        self.net = nn.Sequential(
            nn.Conv2d(4 + (state_channels if use_state else 0), 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
        )
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor, state: torch.Tensor, probability: torch.Tensor) -> torch.Tensor:
        """Return logits [B] for x [B,3,H,W], state [B,C,H,W] and probability [B,1,H,W]."""
        parts = [x, probability]
        if self.use_state:
            parts.append(state / state.square().mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6))
        z = self.net(torch.cat(parts, dim=1))
        return self.out(z.mean((2, 3)) if self.pool == "mean" else z.amax((2, 3))).squeeze(1)
