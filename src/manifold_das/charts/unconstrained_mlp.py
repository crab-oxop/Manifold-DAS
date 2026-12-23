"""NEGATIVE CONTROL ONLY: an invertible MLP chart with no Lipschitz cap.

Affine coupling layers, y = x * exp(scale(o)) + shift(o), whose scale and shift come from
MLPs. The layers alternate between changing the swapped coordinates (given the rest) and
the rest (given the swapped ones). Being exactly invertible, this isolates one difference
from the real charts: unlimited capacity to bend space, as in Sutter et al. (2025).
"""

import math

import torch
import torch.nn as nn

from .base import InvertibleChart

MAX_LOG_SCALE = 8.0  # only prevents float overflow; allows stretching by e^8 per layer


class UnconstrainedMLPChart(InvertibleChart):
    """Defaults: one swapped coordinate. Use ambient_dim = embed_dim for a full-space map."""

    def __init__(self, ambient_dim: int = 2, causal_dims: int = 1, width: int = 128, num_layers: int = 3):
        if causal_dims >= ambient_dim:
            raise ValueError("coupling layers need causal_dims < ambient_dim")
        super().__init__(ambient_dim, causal_dims, math.inf)
        k, rest = causal_dims, ambient_dim - causal_dims
        self.nets = nn.ModuleList()
        for i in range(num_layers):
            n_in, n_out = (rest, k) if self._changes_causal(i, num_layers) else (k, rest)
            net = nn.Sequential(nn.Linear(n_in, width), nn.GELU(),
                                nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2 * n_out))
            nn.init.normal_(net[-1].weight, std=1e-3)  # starts near identity
            nn.init.zeros_(net[-1].bias)
            self.nets.append(net)
        self.register_buffer("mu", torch.zeros(ambient_dim))
        self.register_buffer("sigma", torch.ones(()))

    @torch.no_grad()
    def fit(self, z_train: torch.Tensor) -> None:
        self.mu.copy_(z_train.mean(0))
        self.sigma.copy_(z_train.std() + 1e-5)

    @staticmethod
    def _changes_causal(i: int, num_layers: int) -> bool:
        """Alternate, ending on the swapped coordinates."""
        return (num_layers - 1 - i) % 2 == 0

    def _layer(self, x: torch.Tensor, i: int, invert: bool) -> torch.Tensor:
        causal, rest = x[..., : self.causal_dims], x[..., self.causal_dims:]
        swap_side = self._changes_causal(i, len(self.nets))
        target, others = (causal, rest) if swap_side else (rest, causal)
        raw_scale, shift = self.nets[i](others).chunk(2, -1)
        scale = MAX_LOG_SCALE * torch.tanh(raw_scale / MAX_LOG_SCALE)
        new = (target - shift) * torch.exp(-scale) if invert else target * torch.exp(scale) + shift
        return torch.cat([new, rest] if swap_side else [causal, new], -1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = (z - self.mu) / self.sigma
        for i in range(len(self.nets)):
            z = self._layer(z, i, invert=False)
        return z

    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        for i in reversed(range(len(self.nets))):
            c = self._layer(c, i, invert=True)
        return c * self.sigma + self.mu
