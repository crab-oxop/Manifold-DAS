"""Forward, backward and one optimizer step through pyvene on a tiny random GPT-2."""

import math

import pytest
import pyvene as pv
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from manifold_das import (CircleTorusChart, CurvedSplineArcChart, Linear1DChart, LinearMDChart,
                          ManifoldDASIntervention, UnconstrainedMLPChart, manifold_das_loss)

CHARTS = [Linear1DChart, LinearMDChart, CircleTorusChart, lambda: CircleTorusChart(2), CurvedSplineArcChart,
          UnconstrainedMLPChart]


@pytest.mark.parametrize("make", CHARTS)
def test_gradient_step(make):
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=16, n_embd=32, n_layer=2, n_head=2)).eval()
    model.requires_grad_(False)
    iv = ManifoldDASIntervention(32, make())
    pv_model = pv.IntervenableModel(
        pv.IntervenableConfig([{"layer": 0, "component": "block_output", "intervention": iv}]), model)
    base, source = torch.randint(0, 50, (8, 6)), torch.randint(0, 50, (8, 6))
    where = {"sources->base": 3}

    _, same = pv_model({"input_ids": base}, [{"input_ids": base}], where)
    torch.testing.assert_close(same.logits, model(base).logits, atol=1e-4, rtol=0)

    before = [p.detach().clone() for p in iv.parameters()]
    opt = torch.optim.AdamW(iv.parameters(), lr=1e-2, weight_decay=0.0)
    _, out = pv_model({"input_ids": base}, [{"input_ids": source}], where)
    loss = manifold_das_loss(out.logits[:, -1], torch.randint(0, 50, (8,)), iv.chart)
    loss.backward()
    assert math.isfinite(loss.item())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in iv.parameters())
    assert all(p.grad is None for p in model.parameters())
    opt.step()
    assert any((p - q).abs().max() > 1e-4 for p, q in zip(iv.parameters(), before))
