import pytest
import torch

from helpers import CHARTS, scramble
from manifold_das import CircleTorusChart


@pytest.mark.parametrize("scrambled", [False, True])
@pytest.mark.parametrize("name", CHARTS)
def test_round_trip(name, scrambled):
    # Rounding error grows with L: a float32 angle (error ~1e-7) can be amplified ~L^2 times
    # on the way back. At extreme parameters, L > 4 is therefore checked in float64.
    dtype = torch.float64 if scrambled and name.endswith(("L8.0", "Linf")) else torch.float32
    for seed in range(5):
        torch.manual_seed(seed)
        chart = CHARTS[name]()
        if scrambled:
            scramble(chart, seed)
        chart.to(dtype)
        z = 1.5 * torch.randn(4000, chart.ambient_dim, dtype=dtype)
        assert (chart.inverse(chart(z)) - z).abs().max() < 1e-5


def test_circle_at_and_near_the_origin():
    chart = CircleTorusChart(1, 2.0)
    z = torch.tensor([[0.0, 0.0], [1e-6, 0.0], [0.0, -1e-3], [-1e-2, 1e-2]], requires_grad=True)
    c = chart(z)
    assert (chart.inverse(c) - z).abs().max() < 1e-5
    c.sum().backward()
    assert all(p.grad.isfinite().all() for p in [z, *(q for q in chart.parameters() if q.grad is not None)])


def test_circle_inverse_gradient_matches_finite_differences():
    chart = scramble(CircleTorusChart(1, 2.0), 0).double()
    z = torch.tensor([[1.0, 0.5], [-1.0, 0.8]], dtype=torch.double)
    c = chart(z).detach().requires_grad_()
    assert torch.autograd.gradcheck(chart.inverse, (c,))

    def through_fourier(raw):
        return torch.func.functional_call(_Inverse(chart), {"chart.raw_fourier": raw}, (c.detach(),))

    assert torch.autograd.gradcheck(through_fourier, (chart.raw_fourier.detach().requires_grad_(),))


class _Inverse(torch.nn.Module):
    def __init__(self, chart):
        super().__init__()
        self.chart = chart

    def forward(self, c):
        return self.chart.inverse(c)
