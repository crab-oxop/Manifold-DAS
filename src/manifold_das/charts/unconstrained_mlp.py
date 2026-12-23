"""NEGATIVE CONTROL ONLY: an invertible MLP chart with no Lipschitz cap.

Three affine coupling layers, y = x * exp(scale(o)) + shift(o), whose scale and shift
come from width-128 MLPs. Being exactly invertible, it isolates one difference from
the real charts: unlimited capacity to bend space, as in Sutter et al. (2025).
"""

import math

import torch
import torch.nn as nn

from .base import InvertibleChart

MAX_LOG_SCALE = 8.0  # only prevents float overflow; allows stretching by e^8 per layer


class UnconstrainedMLPChart(InvertibleChart):
    def __init__(self, ambient_dim: int = 2, width: int = 128, num_layers: int = 3):
        if ambient_dim < 2:
            raise ValueError("coupling layers need ambient_dim >= 2")
        super().__init__(ambient_dim, 1, math.inf)
        self.targets = [(i - num_layers + 1) % ambient_dim for i in range(num_layers)]
        self.nets = nn.ModuleList()
        for _ in self.targets:
            net = nn.Sequential(nn.Linear(ambient_dim - 1, width), nn.GELU(),
                                nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
            nn.init.normal_(net[-1].weight, std=1e-3)  # starts near identity
            nn.init.zeros_(net[-1].bias)
            self.nets.append(net)

    def _apply_layer(self, x: torch.Tensor, i: int, invert: bool) -> torch.Tensor:
        t = self.targets[i]
        others = [j for j in range(self.ambient_dim) if j != t]
        raw_scale, shift = self.nets[i](x[..., others]).unbind(-1)
        scale = MAX_LOG_SCALE * torch.tanh(raw_scale / MAX_LOG_SCALE)
        cols = list(x.unbind(-1))
        cols[t] = (cols[t] - shift) * torch.exp(-scale) if invert else cols[t] * torch.exp(scale) + shift
        return torch.stack(cols, -1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        for i in range(len(self.nets)):
            z = self._apply_layer(z, i, invert=False)
        return z

    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        for i in reversed(range(len(self.nets))):
            c = self._apply_layer(c, i, invert=True)
        return c
