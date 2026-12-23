"""Circle (S^1) and torus (T^n) charts: swap angles, keep radii.

z is first centred on the training mean and divided by one overall scale (`fit`), so
learning rates mean the same for any model. Then for each 2-D block:  u = A (z - c),  r = sqrt(|u|^2 + EPS),  th = atan2(u2, u1),
and the swapped coordinate is th. A has singular values in [1/sqrt(L), sqrt(L)], so it
can turn an ellipse into a circle, with a stretch ratio of at most L.

The polar step itself stretches angles by 1/r, so no global bound exists: the whole
chart is bi-Lipschitz only for |u| >= r_min, with angles compared modulo 2*pi (see
`wrapped_difference`).

There is deliberately no learned warp g(th): a swap computes g^-1(g(th_source)) =
th_source, so relabelling the angle can never change an intervention.
"""

import math

import torch
import torch.nn as nn

from .base import InvertibleChart, finite_bound

EPS = 1e-4  # inside the forward square root; removed again by the inverse


def wrapped_difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Signed angle a - b, wrapped to [-pi, pi), so that +pi and -pi are neighbours."""
    return torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi


class CircleTorusChart(InvertibleChart):
    """n_circles=1: S^1 (m=2, k=1).  n_circles=2: T^2 (m=4, k=2).  In general m=2n, k=n."""

    def __init__(self, n_circles: int = 1, lipschitz_bound: float = 2.0):
        if n_circles < 1:
            raise ValueError("n_circles must be at least 1")
        super().__init__(2 * n_circles, n_circles, lipschitz_bound)
        self.center = nn.Parameter(torch.zeros(n_circles, 2))
        # A = diag(s) R(axis): an SVD we own, so capping s is exact. A further rotation on
        # the left would only add a constant to th, which a swap cannot see.
        self.axis = nn.Parameter(torch.zeros(n_circles))
        self.raw_log_s = nn.Parameter(torch.zeros(n_circles, 2))
        self.register_buffer("mu", torch.zeros(2 * n_circles))
        self.register_buffer("sigma", torch.ones(()))

    @torch.no_grad()
    def fit(self, z_train: torch.Tensor) -> None:
        self.mu.copy_(z_train.mean(0))
        self.sigma.copy_((z_train - self.mu).square().mean().sqrt() + 1e-5)

    def singular_values(self) -> torch.Tensor:
        """[n, 2], each in [1/sqrt(L), sqrt(L)]."""
        half_log_L = 0.5 * math.log(finite_bound(self.lipschitz_bound))
        return torch.exp(half_log_L * torch.tanh(self.raw_log_s))

    def rotation(self) -> torch.Tensor:
        """[n, 2, 2]."""
        c, s = torch.cos(self.axis), torch.sin(self.axis)
        return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = ((z - self.mu) / self.sigma).unflatten(-1, (-1, 2)) - self.center  # [..., n, 2]
        u = torch.einsum("nij,...nj->...ni", self.rotation(), x) * self.singular_values()
        r = torch.sqrt(u.square().sum(-1) + EPS)                             # [..., n]
        # atan2 has no gradient at exactly (0, 0); use angle 0 there instead.
        at_origin = (u == 0).all(-1)
        th = torch.atan2(u[..., 1], torch.where(at_origin, torch.ones_like(r), u[..., 0]))
        return torch.cat([th, r], dim=-1)

    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        th, r_eps = c.chunk(2, -1)
        r = torch.sqrt((r_eps.square() - EPS).clamp(min=1e-14))      # undo EPS exactly
        u = torch.stack([r * torch.cos(th), r * torch.sin(th)], -1)  # [..., n, 2]
        x = torch.einsum("nji,...nj->...ni", self.rotation(), u / self.singular_values())
        return (x + self.center).flatten(-2) * self.sigma + self.mu

    def curvature_penalty(self) -> torch.Tensor:
        """How far A is from a rotation."""
        return torch.log(self.singular_values()).square().mean()
