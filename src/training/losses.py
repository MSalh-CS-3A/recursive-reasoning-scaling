"""Loss functions implementing docs/LOSS_AND_EVALUATION.md (issue #4).

Includes:
- `compute_free_pos_weight`: computes rho = N_free_neg / N_pos on the training subset only.
- `PlainBCELoss`: unweighted mean BCE over all raster pixels (reference control).
- `WeightedFreeWallBCELoss`: primary baseline combining weighted free-cell BCE and
  a normalized wall-error BCE term with weight `lambda_wall` (default 0.2).
- `WeightedFreeWallDiceBCELoss`: optional overlap ablation mixing free-cell BCE
  and free-cell soft Dice while preserving `lambda_wall`.
- `compute_step_loss`: applies any per-step loss to [B, 1, H, W] (M0/M1) or
  averages across steps for [B, T, 1, H, W] (M2).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def compute_free_pos_weight(dataset) -> dict[str, float | int]:
    """Compute class balance statistics from a training dataset only.

    Returns a dictionary containing `pos_weight` (rho = free_neg / pos) along with
    exact pixel counts for logging and verification.
    """
    pos_pixels = 0
    free_pixels = 0
    total_pixels = 0
    for idx in range(len(dataset)):
        x, y, *_ = dataset[idx]
        walls = x[0] > 0.5
        free = ~walls
        target = y[0] > 0.5
        pos_pixels += int(target.sum().item())
        free_pixels += int(free.sum().item())
        total_pixels += int(target.numel())

    if pos_pixels == 0:
        raise ValueError("Training subset contains zero positive path pixels")
    free_neg = free_pixels - pos_pixels
    wall_pixels = total_pixels - free_pixels
    return {
        "positive_pixels": pos_pixels,
        "free_pixels": free_pixels,
        "wall_pixels": wall_pixels,
        "free_neg_pixels": free_neg,
        "pos_weight": free_neg / pos_pixels,
        "all_neg_to_pos": (total_pixels - pos_pixels) / pos_pixels,
    }


class PlainBCELoss(nn.Module):
    """Reference unweighted mean BCE over every raster pixel."""

    def forward(self, logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        del x  # unused by plain BCE
        return F.binary_cross_entropy_with_logits(logits, y)


class WeightedFreeWallBCELoss(nn.Module):
    """Proposed primary baseline: weighted free-cell BCE + normalized wall BCE."""

    def __init__(self, pos_weight: float, lambda_wall: float = 0.2) -> None:
        super().__init__()
        if pos_weight <= 0:
            raise ValueError("pos_weight must be positive")
        if not 0.0 <= lambda_wall <= 1.0:
            raise ValueError("lambda_wall must be in [0, 1]")
        self.pos_weight = float(pos_weight)
        self.lambda_wall = float(lambda_wall)

    def _per_maze_components(
        self, logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x[:, 0:1] is the wall mask (1 = wall, 0 = free); y is [B, 1, H, W].
        walls = (x[:, 0:1] > 0.5).to(logits.dtype)
        free = 1.0 - walls
        rho = torch.tensor(self.pos_weight, dtype=logits.dtype, device=logits.device)

        bce_weighted = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=rho, reduction="none"
        )
        weight_map = rho * y + (1.0 - y)
        free_denom = (free * weight_map).sum(dim=(1, 2, 3)).clamp_min(1e-12)
        l_free = (free * bce_weighted).sum(dim=(1, 2, 3)) / free_denom

        wall_counts = walls.sum(dim=(1, 2, 3))
        has_walls = wall_counts > 0
        wall_bce = F.softplus(logits)
        l_wall = torch.where(
            has_walls,
            (walls * wall_bce).sum(dim=(1, 2, 3)) / wall_counts.clamp_min(1.0),
            torch.zeros_like(l_free),
        )
        return l_free, l_wall, has_walls

    def forward(self, logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        l_free, l_wall, has_walls = self._per_maze_components(logits, x, y)
        combined = torch.where(
            has_walls,
            (1.0 - self.lambda_wall) * l_free + self.lambda_wall * l_wall,
            l_free,
        )
        return combined.mean()


class WeightedFreeWallDiceBCELoss(WeightedFreeWallBCELoss):
    """Optional overlap ablation: free-cell BCE + soft Dice plus wall term."""

    def __init__(
        self,
        pos_weight: float,
        lambda_wall: float = 0.2,
        gamma: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(pos_weight=pos_weight, lambda_wall=lambda_wall)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        l_free, l_wall, has_walls = self._per_maze_components(logits, x, y)
        free = (x[:, 0:1] <= 0.5).to(logits.dtype)
        probs = torch.sigmoid(logits) * free
        targets = y * free
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        l_dice = 1.0 - (2.0 * intersection + self.eps) / (denom + self.eps)

        free_mix = (1.0 - self.gamma) * l_free + self.gamma * l_dice
        combined = torch.where(
            has_walls,
            (1.0 - self.lambda_wall) * free_mix + self.lambda_wall * l_wall,
            free_mix,
        )
        return combined.mean()


def build_loss(loss_cfg: dict, pos_weight: float) -> nn.Module:
    """Instantiate the configured loss function."""
    name = str(loss_cfg.get("name", "weighted_free_wall_bce")).lower()
    lambda_wall = float(loss_cfg.get("lambda_wall", 0.2))
    if name == "plain_bce":
        return PlainBCELoss()
    if name == "weighted_free_wall_bce":
        return WeightedFreeWallBCELoss(pos_weight=pos_weight, lambda_wall=lambda_wall)
    if name == "weighted_free_wall_dice_bce":
        return WeightedFreeWallDiceBCELoss(
            pos_weight=pos_weight,
            lambda_wall=lambda_wall,
            gamma=float(loss_cfg.get("gamma", 0.5)),
            eps=float(loss_cfg.get("eps", 1e-6)),
        )
    raise ValueError(f"Unknown loss name: {name}")


def compute_step_loss(
    loss_fn: nn.Module, logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Apply `loss_fn` to final logits [B, 1, H, W] or mean over steps [B, T, 1, H, W]."""
    if logits.ndim == 4:
        return loss_fn(logits, x, y)
    if logits.ndim == 5:
        step_losses = [loss_fn(logits[:, t], x, y) for t in range(logits.shape[1])]
        return torch.stack(step_losses).mean()
    raise ValueError(f"Expected logits with 4 or 5 dims, got shape {tuple(logits.shape)}")
