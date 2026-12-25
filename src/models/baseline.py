"""Feedforward residual CNN baseline (M0) without weight tying (issue #4).

Uses the same per-block residual + input-reinjection structure as the planned
recurrent model M1, but with independent (untied) parameters per block:
- `num_blocks=1` gives an exact parameter-matched feedforward baseline to M1.
- `num_blocks=T_train` (e.g. 8) gives an exact compute-matched feedforward baseline to M1.
"""

from __future__ import annotations

import torch
from torch import nn


class ResidualConvBlock(nn.Module):
    """Two-layer 3x3 convolutional residual block with optional input reinjection."""

    def __init__(
        self,
        hidden_channels: int,
        in_channels: int = 3,
        kernel_size: int = 3,
        num_layers: int = 2,
        reinject_input: bool = True,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve spatial dimensions")
        padding = kernel_size // 2
        self.reinject_input = reinject_input
        first_in = hidden_channels + in_channels if reinject_input else hidden_channels

        layers: list[nn.Module] = []
        for idx in range(num_layers):
            c_in = first_in if idx == 0 else hidden_channels
            layers.append(nn.Conv2d(c_in, hidden_channels, kernel_size=kernel_size, padding=padding))
            layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        block_in = torch.cat([h, x], dim=1) if self.reinject_input else h
        return h + self.net(block_in)


class FeedforwardMazeCNN(nn.Module):
    """M0: fully convolutional feedforward residual CNN with untied block weights."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        num_blocks: int = 1,
        kernel_size: int = 3,
        block_layers: int = 2,
        reinject_input: bool = True,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")
        padding = kernel_size // 2
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_blocks = num_blocks
        self.kernel_size = kernel_size
        self.block_layers = block_layers
        self.reinject_input = reinject_input

        self.stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=padding)
        self.blocks = nn.ModuleList(
            [
                ResidualConvBlock(
                    hidden_channels=hidden_channels,
                    in_channels=in_channels,
                    kernel_size=kernel_size,
                    num_layers=block_layers,
                    reinject_input=reinject_input,
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_all: bool = False,
    ) -> torch.Tensor:
        del steps  # Non-iterating feedforward baseline ignores the iteration budget (docs/MODEL_INTERFACE.md).
        h = torch.relu(self.stem(x))
        for block in self.blocks:
            h = block(h, x)
        logits = self.head(h)
        if return_all:
            return logits.unsqueeze(1)
        return logits


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_conv_macs(model: nn.Module, input_shape: tuple[int, int, int, int] = (1, 3, 15, 15)) -> int:
    """Estimate Conv2d MACs for a single forward pass using forward hooks.

    Convention: 1 MAC = 1 multiply-accumulate per output element:
        H_out * W_out * C_out * (C_in / groups) * K_h * K_w.
    FLOPs are approximately 2 * MACs.
    """
    total_macs = 0
    handles = []

    def hook(module: nn.Conv2d, _inputs, output: torch.Tensor) -> None:
        nonlocal total_macs
        _, c_out, h_out, w_out = output.shape
        k_h, k_w = module.kernel_size
        c_in_per_group = module.in_channels // module.groups
        total_macs += int(h_out * w_out * c_out * c_in_per_group * k_h * k_w)

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(hook))

    was_training = model.training
    device = next(model.parameters()).device
    try:
        model.eval()
        with torch.no_grad():
            dummy = torch.zeros(input_shape, device=device)
            model(dummy)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return total_macs


def build_model(model_cfg: dict) -> nn.Module:
    """Factory for project models from YAML config."""
    name = str(model_cfg.get("name", "cnn_baseline")).lower()
    if name in {"cnn_baseline", "m0", "m0_param", "m0_compute"}:
        default_blocks = int(model_cfg.get("train_iterations", 8)) if name == "m0_compute" else 1
        num_blocks = int(model_cfg.get("num_blocks", default_blocks))
        return FeedforwardMazeCNN(
            in_channels=int(model_cfg.get("in_channels", 3)),
            hidden_channels=int(model_cfg.get("hidden_channels", 64)),
            num_blocks=num_blocks,
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            block_layers=int(model_cfg.get("recurrent_block_layers", 2)),
            reinject_input=bool(model_cfg.get("reinject_input", True)),
        )
    raise ValueError(f"Unknown model name: {name}")
