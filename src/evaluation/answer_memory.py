"""Inference-only, causal selection of whole dense predictions by confidence."""

import torch
import torch.nn.functional as F


def confidence_score(logits: torch.Tensor, threshold: float = 0.0) -> torch.Tensor:
    """Mean log confidence in the thresholded decisions, over the last three dimensions [C,H,W]."""
    return -F.softplus(-(logits - threshold).abs()).mean(dim=(-3, -2, -1))


@torch.no_grad()
def confidence_steps(logits: torch.Tensor, anchor: int = 8, threshold: float = 0.0) -> torch.Tensor:
    """Return one-based source steps [B,T] for raw outputs up to anchor and the best prefix since.

    Score by mean log confidence in the thresholded binary decisions. The threshold
    is in logit units. Never inspect targets, inputs, future proposals or path validity.
    Keep the earlier answer on ties. This heuristic does not certify correctness.
    """
    if logits.ndim != 5 or not 1 <= anchor <= logits.shape[1]:
        raise ValueError("Expected [B,T,C,H,W] logits and an anchor within the trajectory")
    scores = confidence_score(logits, threshold)
    indices = torch.arange(1, logits.shape[1] + 1, device=logits.device).expand(logits.shape[0], -1).clone()
    best = scores[:, anchor - 1]
    for i in range(anchor, logits.shape[1]):
        better = scores[:, i] > best
        indices[:, i] = torch.where(better, i + 1, indices[:, i - 1])
        best = torch.maximum(best, scores[:, i])
    return indices


@torch.no_grad()
def compare_readouts(logits: torch.Tensor, targets: torch.Tensor, anchor: int,
                     threshold: float, budgets: list[int]) -> list[dict]:
    """Exact-mask counts for Wilson trees. Choose source steps before comparing with labels."""
    if targets.shape != logits[:, 0].shape:
        raise ValueError("Expected one binary target mask per example")
    indices = confidence_steps(logits, anchor, threshold)
    exact = ((logits >= threshold) == targets[:, None].bool()).flatten(2).all(-1)
    chosen = exact.gather(1, indices - 1)
    base = exact[:, anchor - 1]
    rows = []
    for step in budgets:
        if step <= anchor:
            continue
        for name, outcomes in (("last", exact), ("confidence", chosen)):
            end = outcomes[:, step - 1]
            rows.append({
                "readout": name, "step": step, "n": len(base), "anchor": anchor,
                "anchor_solved": int(base.sum()), "solved": int(end.sum()),
                "lost": int((base & ~end).sum()), "gained": int((~base & end).sum()),
                "kept_continuously": int(outcomes[:, anchor-1:step].all(dim=1).sum()),
            })
    return rows
