import pytest
import torch
import torch.nn.functional as F

from manifold_das import CircleTorusChart, manifold_das_loss, off_target_kl


def test_off_target_kl_ignores_target_tokens_only():
    torch.manual_seed(0)
    base, targets = torch.randn(4, 10), torch.tensor([[0, 1]] * 4)
    changed = base.clone()
    changed[:, :2] += 5.0
    assert off_target_kl(base, changed, targets).abs() < 1e-6
    changed[:, 5] += 1.0
    changed.requires_grad_()
    kl = off_target_kl(base, changed, targets)
    p, q = base[:, 2:].softmax(-1), changed[:, 2:].softmax(-1)
    assert kl.item() == pytest.approx((p * (p / q).log()).sum(-1).mean().item(), abs=1e-6)
    kl.backward()
    assert changed.grad.isfinite().all()


def test_loss_terms_add_up():
    torch.manual_seed(0)
    chart, logits, y = CircleTorusChart(1, 2.0), torch.randn(4, 10), torch.arange(4)
    assert manifold_das_loss(logits, y, chart).item() == pytest.approx(F.cross_entropy(logits, y).item())
    with torch.no_grad():
        chart.raw_log_s.fill_(0.5)
    assert manifold_das_loss(logits, y, chart) > F.cross_entropy(logits, y)
    with pytest.raises(ValueError):
        manifold_das_loss(logits, y, chart, lambda_kl=0.1)


def test_off_target_kl_is_zero_when_every_token_is_a_target():
    logits = torch.randn(3, 2)
    assert off_target_kl(logits, -logits, torch.tensor([[0, 1]] * 3)) == 0
    # Mixed rows: only the first has an off-target token, and it holds all the renormalized mass.
    assert off_target_kl(logits, -logits, torch.tensor([[0, 0], [0, 1], [0, 1]])).abs() < 1e-6
