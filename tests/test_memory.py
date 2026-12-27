"""Generic two-state refinement, budget consistency and paired controls."""

import pytest
import torch

from src.models import build_model, check_model_contract, count_parameters, estimate_conv_macs
from src.training import seed_model_init


@pytest.mark.parametrize("size", [15, 21, 31])
def test_memory_is_generic_and_differentiable(size):
    seed_model_init(42)
    net = build_model({"name": "m3", "in_channels": 5, "hidden_channels": 8})
    x = torch.randn(2, 5, size, size)
    # Five continuous channels deliberately have no maze semantics.
    assert check_model_contract(build_model({"name": "m3"}), x[:, :3], steps=5)
    torch.testing.assert_close(net(x, steps=3), net(x, steps=5, return_all=True)[:, 2])
    seq = net(x, steps=8, return_all=True)
    assert seq.shape == (2, 8, 1, size, size)
    seq[:, -1].square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in net.parameters())
    with torch.no_grad():
        assert torch.isfinite(net(x, steps=64)).all()
    with pytest.raises(ValueError):
        net(x, steps=0)


def test_comparable_budget():
    m2, m3 = [build_model({"name": name}) for name in ("m2", "m3")]
    for metric in (count_parameters, estimate_conv_macs):
        assert abs(metric(m3) / metric(m2) - 1) < 0.02
