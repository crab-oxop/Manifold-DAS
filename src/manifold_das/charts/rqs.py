"""One-dimensional monotonic rational-quadratic spline (Durkan et al., 2019).

Knots (x_i, y_i) with slopes d_i; identity outside [-B, B].
"""

import torch


def _bin(v: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Index of the bin containing each v; knots is [K+1]."""
    return torch.searchsorted(knots[1:-1].contiguous(), v.contiguous(), right=True)


def rqs_forward(x: torch.Tensor, xk: torch.Tensor, yk: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x [...] -> y [...]; xk, yk, d are [K+1]."""
    inside = (x > xk[0]) & (x < xk[-1])
    v = torch.where(inside, x, torch.zeros_like(x))
    i = _bin(v, xk)
    w, h = xk[i + 1] - xk[i], yk[i + 1] - yk[i]
    s, d0, d1 = h / w, d[i], d[i + 1]
    t = (v - xk[i]) / w
    q = t * (1 - t)
    y = yk[i] + h * (s * t * t + d0 * q) / (s + (d1 + d0 - 2 * s) * q)
    return torch.where(inside, y, x)


def rqs_inverse(y: torch.Tensor, xk: torch.Tensor, yk: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse: the root of a quadratic within the right bin."""
    inside = (y > yk[0]) & (y < yk[-1])
    v = torch.where(inside, y, torch.zeros_like(y))
    i = _bin(v, yk)
    w, h = xk[i + 1] - xk[i], yk[i + 1] - yk[i]
    s, d0, d1 = h / w, d[i], d[i + 1]
    e = v - yk[i]
    k = d1 + d0 - 2 * s
    a, b, c = h * (s - d0) + e * k, h * d0 - e * k, -s * e
    root = torch.sqrt((b * b - 4 * a * c).clamp(min=1e-14))
    x = xk[i] + w * (2 * c / (-b - root))  # this form of the root avoids cancellation
    return torch.where(inside, x, y)
