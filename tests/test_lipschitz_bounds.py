"""Check the hard caps with every parameter pushed to its limit (float64 Jacobians)."""

import math

import pytest
import torch

from helpers import BOUNDS, scramble
from manifold_das import CircleTorusChart, CurvedSplineArcChart
from manifold_das.charts import wrapped_difference
from manifold_das.charts.curved_spline import knot_ratio

R_MIN, R_MAX = 0.5, 3.0  # whitened radii for the circle; below R_MIN angles blow up as 1/r
TOL = 1 + 1e-6


def jacobian_singular_values(f, x):
    """x [N, m] -> [N, m]; f acts on each row independently."""
    x = x.clone().requires_grad_()
    y = f(x)
    rows = [torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)[0] for i in range(y.shape[1])]
    return torch.linalg.svdvals(torch.stack(rows, 1))


@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("num_layers", [2, 3])
@pytest.mark.parametrize("L", BOUNDS)
def test_spline_is_bilipschitz(m, num_layers, L):
    for seed in range(10):
        torch.manual_seed(seed)
        chart = scramble(CurvedSplineArcChart(m, L, num_layers=num_layers), seed, std=5.0).double()
        s = jacobian_singular_values(chart, 12 * torch.rand(4000, m, dtype=torch.double) - 6)
        assert s.max() <= L * TOL and s.min() >= 1 / L / TOL


@pytest.mark.parametrize("slope_cap", [1.01, 1.2, 2.0, 5.0, 14.9])
def test_spline_slope_between_knots_respects_the_cap(slope_cap):
    p, n = knot_ratio(slope_cap), 25
    g = p ** torch.linspace(-1, 1, n, dtype=torch.double)
    s, a, b, t = torch.meshgrid(g, g, g, torch.linspace(0, 1, 101, dtype=torch.double), indexing="ij")
    q = t * (1 - t)
    slope = s**2 * (b * t**2 + 2 * s * q + a * (1 - t) ** 2) / (s + (a + b - 2 * s) * q) ** 2
    assert slope.max() <= slope_cap * TOL and slope.min() >= 1 / slope_cap / TOL


@pytest.mark.parametrize("L", BOUNDS)
def test_circle_components_respect_L(L):
    for seed in range(20):
        chart = scramble(CircleTorusChart(2, L), seed, std=5.0).double()
        s = chart.singular_values()
        assert s.max() <= math.sqrt(L) * TOL and s.min() >= 1 / math.sqrt(L) / TOL
        th = torch.linspace(-math.pi, math.pi, 2001, dtype=torch.double)[:, None].expand(-1, 2)
        slope = chart.warp(th, chart.fourier())[1]
        assert slope.min() >= 1 / L / TOL and slope.max() <= (2 - 1 / L) * TOL


@pytest.mark.parametrize("L", BOUNDS)
def test_circle_chart_is_bilipschitz_away_from_the_centre(L):
    """Real pairs of points, including pairs that straddle the +/-pi seam."""
    upper = (2 - 1 / L) * math.sqrt(L) * (math.pi / 2) / R_MIN  # pi/2: arc length vs chord
    lower = 1 / (L * math.sqrt(L) * R_MAX)
    seam_pairs = 0
    for seed in range(10):
        chart = scramble(CircleTorusChart(1, L), seed, std=5.0).double()
        g = torch.Generator().manual_seed(seed)
        th = 2 * math.pi * torch.rand(20000, generator=g, dtype=torch.double) - math.pi
        th = torch.stack([th, th + 0.3 * torch.randn(20000, generator=g, dtype=torch.double)])
        r = R_MIN + (R_MAX - R_MIN) * torch.rand(2, 20000, generator=g, dtype=torch.double)
        c = torch.stack([chart.warp(th[..., None], chart.fourier())[0][..., 0], torch.sqrt(r**2 + 1e-4)], -1)
        z1, z2 = chart.inverse(c)
        c1, c2 = chart(z1), chart(z2)
        d_angle, d_radius = wrapped_difference(c1[:, 0], c2[:, 0]), c1[:, 1] - c2[:, 1]
        seam_pairs += ((c1[:, 0] - c2[:, 0]).abs() > math.pi).sum().item()
        dz = (z1 - z2).norm(dim=-1)
        ratio = torch.sqrt(d_angle**2 + d_radius**2) / dz
        assert (d_angle.abs() / dz).max() <= upper
        assert (d_radius.abs() / dz).max() <= math.sqrt(L) * TOL
        assert ratio.min() >= lower / TOL
    assert seam_pairs > 100  # the wrap-around case was really exercised


def test_wrapped_difference_crosses_the_seam():
    a, b = torch.tensor(math.pi - 0.01), torch.tensor(-math.pi + 0.01)
    assert wrapped_difference(a, b).abs().item() == pytest.approx(0.02, abs=1e-5)
