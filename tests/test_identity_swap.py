import pytest
import torch

from helpers import CHARTS, scramble
from manifold_das import ManifoldDASIntervention


def make(name, d=64, seed=0):
    torch.manual_seed(seed)
    return ManifoldDASIntervention(d, scramble(CHARTS[name](), seed))


@pytest.mark.parametrize("name", CHARTS)
def test_swapping_in_the_base_changes_nothing(name):
    iv, h = make(name), torch.randn(256, 3, 64)
    assert (iv(h, h.clone()) - h).abs().max() < 1e-5


@pytest.mark.parametrize("name", CHARTS)
def test_swap_moves_only_the_causal_coordinates(name):
    iv = make(name)
    # A small source shift keeps the mixed point inside float32 range for the uncapped charts.
    base = torch.randn(256, 64)
    src = base + 0.1 * torch.randn(256, 64)
    out, U = iv(base, src), iv.U
    perp = lambda h: h - (h @ U) @ U.T
    assert (perp(out) - perp(base)).abs().max() < 1e-5
    assert not torch.allclose(out, base, atol=1e-3)


@pytest.mark.parametrize("name", ["linear1d", "linear2d"])
def test_linear_chart_is_standard_das(name):
    iv, base, src = make(name), torch.randn(32, 64), torch.randn(32, 64)
    P = iv.U @ iv.U.T
    torch.testing.assert_close(iv(base, src), base + (src - base) @ P, atol=1e-5, rtol=0)


@pytest.mark.parametrize("name", ["circle-L2.0", "torus-L2.0"])
def test_circle_swap_takes_source_angle_and_base_radius(name):
    iv, base, src = make(name), torch.randn(64, 64), torch.randn(64, 64)
    chart, k = iv.chart, iv.chart.causal_dims
    c_new, c_b, c_s = chart(iv(base, src) @ iv.U), chart(base @ iv.U), chart(src @ iv.U)
    torch.testing.assert_close(c_new[:, k:], c_b[:, k:], atol=1e-4, rtol=0)
    angle_error = torch.sin((c_new - c_s)[:, :k] / 2).abs()
    # An angle is only as sharp as float error / radius.
    assert (angle_error * c_b[:, k:]).max() < 1e-4


@pytest.mark.parametrize("name", ["circle-L4.0", "torus-L4.0"])
def test_periodic_warp_has_no_effect_on_a_swap(name):
    """g^-1(g(th_source)) = th_source, so the Fourier coefficients are causally inert."""
    iv, base, src = make(name), torch.randn(64, 64), torch.randn(64, 64)
    warped = iv(base, src)
    with torch.no_grad():
        iv.chart.raw_fourier.zero_()
    torch.testing.assert_close(iv(base, src), warped, atol=1e-4, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_in_and_out(dtype):
    iv, h = make("circle-L2.0"), torch.randn(8, 64, dtype=dtype)
    out = iv(h, h.clone())
    assert out.dtype == dtype
    assert (out.float() - h.float()).abs().max() <= 2 * torch.finfo(dtype).eps * h.float().abs().max()
