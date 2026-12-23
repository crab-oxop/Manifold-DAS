import pytest
import torch
import torch.nn.functional as F

from manifold_das import CircleTorusChart, CurvedSplineArcChart, LinearMDChart, ManifoldDASIntervention


def orthogonality_error(iv):
    return (iv.U.T @ iv.U - torch.eye(iv.chart.ambient_dim)).abs().max()


@pytest.mark.parametrize("make", [lambda: LinearMDChart(2), lambda: CurvedSplineArcChart(3), lambda: CircleTorusChart(2)])
def test_orthonormal_at_init_after_pca_and_after_training(make):
    torch.manual_seed(0)
    iv = ManifoldDASIntervention(768, make())
    assert orthogonality_error(iv) < 1e-5
    h = torch.randn(200, 768) * torch.linspace(3, 0.1, 768)
    iv.init_from_pca(h)
    assert orthogonality_error(iv) < 1e-5
    before = iv.U.detach().clone()
    opt = torch.optim.AdamW(iv.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(50):
        opt.zero_grad()
        F.mse_loss(iv(h[:100], h[100:]), h[100:]).backward()
        opt.step()
    assert orthogonality_error(iv) < 1e-5
    assert (iv.U - before).abs().max() > 1e-3  # training really moved U


def test_pca_init_finds_the_planted_plane():
    torch.manual_seed(0)
    plane = torch.linalg.qr(torch.randn(64, 2))[0]
    h = 10 * torch.randn(500, 2) @ plane.T + 0.1 * torch.randn(500, 64)
    iv = ManifoldDASIntervention(64, LinearMDChart(2))
    iv.init_from_pca(h)
    assert torch.linalg.svdvals(iv.U.T @ plane).min() > 0.999
