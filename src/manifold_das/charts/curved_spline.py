"""Curved 1-D arc chart: bounded spline coupling layers that straighten an arc.

Each layer changes one coordinate x and keeps the others, o, fixed:
    y = spline(x) + shift(o)
Its Jacobian is [[a, b], [0, I]] with a = spline'(x) and b = d shift / d o. Capping
the spline alone does not cap the layer, because b also stretches space, so each
layer splits its allowance S = L^(1/num_layers) between the two:
    a in [1/sqrt(S), sqrt(S)]    and    |b| <= (S - 1) sqrt(S + 1) / S.
This b is the largest that keeps both singular values of the Jacobian in [1/S, S].
Multiplying the layers gives the bound L in standardized coordinates.
"""

import math

import torch
import torch.nn as nn

from .base import InvertibleChart, finite_bound
from .rqs import rqs_forward, rqs_inverse


def knot_ratio(slope_cap: float) -> float:
    """Largest p such that knot slopes and bin slopes in [1/p, p] keep spline' in [1/cap, cap].

    Between knots an RQS can be flatter or steeper than its knots; the worst case is
    2 / (p + p^3), so solve p + p^3 = 2 * cap. That worst case holds for p <= 3
    (tests check it), so p is limited to 3.
    """
    lo, hi = 1.0, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid + mid**3 <= 2 * slope_cap else (lo, mid)
    return lo


class SplineCoupling(nn.Module):
    def __init__(self, m: int, target: int, bound: float, num_bins: int, box: float, width: int = 32):
        super().__init__()
        self.target, self.box = target, box
        self.others = [i for i in range(m) if i != target]
        self.ratio = knot_ratio(math.sqrt(bound))
        self.max_shift_slope = (bound - 1) * math.sqrt(bound + 1) / bound
        self.raw_width = nn.Parameter(torch.zeros(num_bins))
        self.raw_slope = nn.Parameter(torch.zeros(num_bins))
        self.raw_deriv = nn.Parameter(torch.zeros(num_bins - 1))
        self.w1 = nn.Parameter(torch.randn(width, m - 1) / math.sqrt(width))
        self.b1 = nn.Parameter(torch.randn(width))
        self.w2 = nn.Parameter(1e-2 * torch.randn(width) / math.sqrt(width))  # starts near identity

    def knots(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Knot x, y and slope, each [K+1]. All-zero parameters give the identity."""
        p, K = self.ratio, len(self.raw_width)
        frac = 0.02 + (1 - 0.02 * K) * torch.softmax(self.raw_width, 0)  # sums to 1
        # Bin slopes average to 1 (the box maps onto itself) and stay in [1/p, p].
        dev = torch.tanh(self.raw_slope)
        dev = dev - (frac * dev).sum()
        shrink = torch.minimum((p - 1) / dev.max().clamp(min=1e-6),
                               (1 - 1 / p) / (-dev.min()).clamp(min=1e-6)).clamp(max=1.0)
        slope = 1 + shrink * dev
        zero = frac.new_zeros(1)
        x = torch.cat([zero, torch.cumsum(frac, 0)[:-1], zero + 1])
        y = torch.cat([zero, torch.cumsum(frac * slope, 0)[:-1], zero + 1])
        # Slope 1 at both ends joins smoothly onto the identity outside the box.
        d = torch.cat([zero + 1, torch.exp(math.log(p) * torch.tanh(self.raw_deriv)), zero + 1])
        return self.box * (2 * x - 1), self.box * (2 * y - 1), d

    def shift_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Both layers scaled to spectral norm <= 1; tanh is 1-Lipschitz."""
        w1 = self.w1 / torch.linalg.matrix_norm(self.w1, ord=2).clamp(min=1.0)
        return w1, self.w2 / torch.linalg.vector_norm(self.w2).clamp(min=1.0)

    def shift(self, o: torch.Tensor) -> torch.Tensor:
        """o [..., m-1] -> [...], with gradient norm <= max_shift_slope."""
        w1, w2 = self.shift_weights()
        return self.max_shift_slope * (torch.tanh(o @ w1.T + self.b1) @ w2)

    def _replace(self, x: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        cols = list(x.unbind(-1))
        cols[self.target] = new
        return torch.stack(cols, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._replace(x, rqs_forward(x[..., self.target], *self.knots()) + self.shift(x[..., self.others]))

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return self._replace(y, rqs_inverse(y[..., self.target] - self.shift(y[..., self.others]), *self.knots()))

    def penalty(self) -> torch.Tensor:
        x, y, d = self.knots()
        w1, w2 = self.shift_weights()
        log_slope = torch.log(y.diff() / x.diff())
        return (torch.log(d).square().mean() + log_slope.square().mean()
                + (self.max_shift_slope * (w2 @ w1)).square().sum())


class CurvedSplineArcChart(InvertibleChart):
    """Swaps one curved coordinate s = c[..., 0] of an m-dimensional subspace."""

    def __init__(self, ambient_dim: int = 2, lipschitz_bound: float = 2.0,
                 num_layers: int = 3, num_bins: int = 8, box: float = 5.0):
        if ambient_dim < 2:
            raise ValueError("a curved arc needs ambient_dim >= 2")
        super().__init__(ambient_dim, 1, lipschitz_bound)
        self.box = box
        step = finite_bound(self.lipschitz_bound) ** (1 / num_layers)
        # Cycle through the coordinates and finish on 0, the one that is swapped.
        targets = [(i - num_layers + 1) % ambient_dim for i in range(num_layers)]
        self.layers = nn.ModuleList(SplineCoupling(ambient_dim, t, step, num_bins, box) for t in targets)
        self.register_buffer("mu", torch.zeros(ambient_dim))
        self.register_buffer("sigma", torch.ones(ambient_dim))

    @torch.no_grad()
    def fit(self, z_train: torch.Tensor) -> None:
        self.mu.copy_(z_train.mean(0))
        self.sigma.copy_(z_train.std(0) + 1e-5)

    def in_box(self, z: torch.Tensor) -> torch.Tensor:
        return (((z - self.mu) / self.sigma).abs() <= self.box).all(-1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = (z - self.mu) / self.sigma
        for layer in self.layers:
            x = layer(x)
        return x

    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        for layer in reversed(self.layers):
            c = layer.inverse(c)
        return c * self.sigma + self.mu

    def curvature_penalty(self) -> torch.Tensor:
        return torch.stack([layer.penalty() for layer in self.layers]).mean()
