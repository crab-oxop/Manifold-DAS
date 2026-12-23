"""Circle (S^1) and torus (T^2) charts: swap angles, keep radii.

For each 2-D block:  u = A (z - c),  r = sqrt(|u|^2 + EPS),  th = atan2(u2, u1),
and the swapped coordinate is the warped angle g(th).

What is bounded by L, component by component:
  * A has singular values in [1/sqrt(L), sqrt(L)];
  * g' lies in [1/L, 2 - 1/L], which is inside [1/L, L].
The polar step itself stretches angles by 1/r, so no global bound exists: the
whole chart is bi-Lipschitz only for |u| >= r_min, with angles compared modulo
2*pi (see `wrapped_difference`).

The warp cannot change an interchange intervention: the swap computes
g^-1(g(th_source)) = th_source whatever g is. Only U, c and A affect accuracy; g
merely relabels the angle (tests/test_identity_swap.py checks this).
"""

import math

import torch
import torch.nn as nn

from .base import InvertibleChart, finite_bound

EPS = 1e-4  # inside the forward square root; removed again by the inverse


def wrapped_difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Signed angle a - b, wrapped to [-pi, pi), so that +pi and -pi are neighbours."""
    return torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi


def _rotation(angle: torch.Tensor) -> torch.Tensor:
    """angle [n] -> rotation matrices [n, 2, 2]."""
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


class CircleTorusChart(InvertibleChart):
    """n_circles=1: S^1 (m=2, k=1).  n_circles=2: T^2 (m=4, k=2)."""

    def __init__(self, n_circles: int = 1, lipschitz_bound: float = 2.0,
                 n_harmonics: int = 4, newton_steps: int = 8):
        if n_circles not in (1, 2):
            raise ValueError("n_circles must be 1 (circle) or 2 (torus)")
        super().__init__(2 * n_circles, n_circles, lipschitz_bound)
        n, K = n_circles, n_harmonics
        self.newton_steps = newton_steps
        self.center = nn.Parameter(torch.zeros(n, 2))
        # A = R(left) diag(s) R(right): an SVD we own, so clamping s is exact.
        self.angles = nn.Parameter(torch.zeros(2, n))
        self.raw_log_s = nn.Parameter(torch.zeros(n, 2))
        self.raw_fourier = nn.Parameter(torch.zeros(n, K, 2))  # (a_j, b_j)
        self.register_buffer("harmonics", torch.arange(1.0, K + 1))

    @torch.no_grad()
    def fit(self, z_train: torch.Tensor) -> None:
        self.center.copy_(z_train.mean(0).reshape(-1, 2))

    # -- constrained parameters ------------------------------------------------
    def singular_values(self) -> torch.Tensor:
        """[n, 2], each in [1/sqrt(L), sqrt(L)]."""
        half_log_L = 0.5 * math.log(finite_bound(self.lipschitz_bound))
        return torch.exp(half_log_L * torch.tanh(self.raw_log_s))

    def fourier(self) -> torch.Tensor:
        """[n, K, 2], rescaled so sum_j j * |(a_j, b_j)| <= 1 - 1/L."""
        budget = 1.0 - 1.0 / finite_bound(self.lipschitz_bound)
        size = torch.sqrt(self.raw_fourier.square().sum(-1) + 1e-12)  # [n, K]
        total = (self.harmonics * size).sum(-1)                       # [n]
        return self.raw_fourier * (budget / total.clamp(min=max(budget, 1e-3)))[:, None, None]

    # -- periodic warp ----------------------------------------------------------
    def warp(self, th: torch.Tensor, coef: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """th [..., n] -> (g(th), g'(th)), both [..., n]."""
        j = self.harmonics.to(th.dtype)
        sin, cos = torch.sin(j * th[..., None]), torch.cos(j * th[..., None])  # [..., n, K]
        a, b = coef[..., 0], coef[..., 1]
        return th + (a * sin + b * cos).sum(-1), 1 + (j * (a * cos - b * sin)).sum(-1)

    def unwarp(self, target: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        """Solve g(th) = target by Newton steps that fall back to bisection."""
        with torch.no_grad():
            y, co = target.double(), coef.double()
            # |g(th) - th| <= sum|(a_j, b_j)| < 1, so the root is in [y - 1, y + 1].
            lo, hi, th = y - 1, y + 1, y.clone()
            for step in range(60):
                g, dg = self.warp(th, co)
                err = g - y
                if step >= self.newton_steps and err.abs().max() < 1e-10:
                    break
                lo, hi = torch.where(err < 0, th, lo), torch.where(err > 0, th, hi)
                newton = th - err / dg
                th = torch.where((newton >= lo) & (newton <= hi), newton, (lo + hi) / 2)
        # One differentiable step from the root gives the implicit-function gradient.
        g, dg = self.warp(th, coef.double())
        return (th - (g - target.double()) / dg.detach()).to(target.dtype)

    # -- chart -------------------------------------------------------------------
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        left, right = _rotation(self.angles)
        A = left @ torch.diag_embed(self.singular_values()) @ right          # [n, 2, 2]
        u = torch.einsum("nij,...nj->...ni", A, z.unflatten(-1, (-1, 2)) - self.center)
        r = torch.sqrt(u.square().sum(-1) + EPS)                             # [..., n]
        # atan2 has no gradient at exactly (0, 0); use angle 0 there instead.
        at_origin = (u == 0).all(-1)
        th = torch.atan2(u[..., 1], torch.where(at_origin, torch.ones_like(r), u[..., 0]))
        return torch.cat([self.warp(th, self.fourier())[0], r], dim=-1)

    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        n = self.causal_dims
        th = self.unwarp(c[..., :n], self.fourier())
        r = torch.sqrt((c[..., n:].square() - EPS).clamp(min=1e-14))  # undo EPS exactly
        u = torch.stack([r * torch.cos(th), r * torch.sin(th)], -1)   # [..., n, 2]
        left, right = _rotation(self.angles)
        A_inv = right.mT @ torch.diag_embed(1 / self.singular_values()) @ left.mT
        return (torch.einsum("nij,...nj->...ni", A_inv, u) + self.center).flatten(-2)

    def curvature_penalty(self) -> torch.Tensor:
        """Mean squared g'' plus how far A is from a rotation."""
        bend = 0.5 * (self.harmonics[:, None] ** 4 * self.fourier().square()).sum((-2, -1)).mean()
        return bend + torch.log(self.singular_values()).square().mean()
