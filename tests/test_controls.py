import json
import math

import pytest
import torch

from manifold_das import Linear1DChart, contiguous_split, hole_and_tail_split
from manifold_das.metrics import EvalReport, geometry_lift, iia, one_dof_ratio
from manifold_das.trainer import TrainConfig, evaluate, fit_chart, swapped_logits, train_val_split
from tasks import linear_control, mod_add

SPLIT = hole_and_tail_split(range(101), (35, 54), 80)


def test_linear_circuit_reads_only_one_direction():
    net, g = linear_control.LinearCircuit(), torch.Generator().manual_seed(0)
    h = net.hidden(torch.linspace(-1, 1, 50), g)
    off_axis = torch.randn(50, 32)
    off_axis -= (off_axis @ net.w)[:, None] * net.w
    torch.testing.assert_close(net.output(h, h), net.output(h + 5 * off_axis, h), atol=1e-3, rtol=1e-4)


def test_linear_pairs_have_correct_balanced_labels():
    net = linear_control.LinearCircuit()
    data, rows = linear_control.make_pairs(net, SPLIT, "ood_source", 1000, 0), torch.arange(1000)
    assert (data.y_base != data.y_cf).sum() == 500
    assert iia(data.run(data.h_base, rows), data.y_base) == 1.0
    assert iia(data.run(data.h_src, rows), data.y_cf) == 1.0
    assert iia(data.run(data.h_base, rows), data.y_cf) == 0.5  # doing nothing scores 50%


@pytest.mark.parametrize("site", ["operand", "answer"])
def test_mod_add_pairs_match_the_network(site):
    torch.manual_seed(0)
    net = mod_add.ModAddTransformer().requires_grad_(False)
    split = contiguous_split(range(mod_add.P), 68)
    data, rows = mod_add.make_pairs(net, split, "ood_source", 200, 0, site), torch.arange(200)
    # Without a swap, the shortcut from the site must equal the ordinary forward pass.
    out = data.run(data.h_base, rows)
    a, b = mod_add.all_pairs()
    full = net(a, b)
    distance = (out[:, None] - full[None]).abs().amax(-1)          # [200, p*p]
    match = distance.argmin(1)
    assert distance.min(1).values.max() < 1e-5
    assert ((a + b)[match] % mod_add.P == data.y_base).all()
    assert (a[match] < 68).all()


def test_subset_keeps_rows_together():
    net = linear_control.LinearCircuit()
    data, idx = linear_control.make_pairs(net, SPLIT, "in_dist", 100, 0), torch.tensor([7, 3, 50])
    part = data.subset(idx)
    torch.testing.assert_close(part.run(part.h_base, torch.arange(3)), data.run(data.h_base[idx], idx))


def test_training_finds_the_linear_variable():
    net = linear_control.LinearCircuit()
    train = linear_control.make_pairs(net, SPLIT, "in_dist", 3000, 0)
    evals = [linear_control.make_pairs(net, SPLIT, k, 1000, 1) for k in ("in_dist", "ood_source", "ood_both")]
    iv = fit_chart(Linear1DChart, train, seed=0)
    report = evaluate(iv, *evals, chart_name="linear1d", model_name="synthetic", task_name="linear")
    assert math.isfinite(report.off_target_kl)
    assert report.ood_iia > 0.95 and report.ood_iia == pytest.approx(iia(swapped_logits(iv, evals[1]), evals[1].y_cf))


def test_metrics_and_report():
    assert iia(torch.eye(4), torch.tensor([0, 1, 2, 0])) == 0.75
    assert geometry_lift(0.9, 0.6) == pytest.approx(0.3)
    assert one_dof_ratio(0.8, 0.8) == 1.0 and math.isnan(one_dof_ratio(0.5, 0.0))
    row = EvalReport("m", "t", 0, "mlp", 2, 1, math.inf, 0, 1.0, 0.0, 0.0, 0.1, 1.0)
    assert json.loads(row.to_json())["lipschitz_L"] == "inf"


def test_validation_values_never_reach_the_fit():
    data = linear_control.make_pairs(linear_control.LinearCircuit(), SPLIT, "in_dist", 2000, 0)
    torch.manual_seed(0)
    fit, val = train_val_split(data, TrainConfig())
    seen = set(data.values[fit].flatten().tolist())
    assert len(fit) and len(val) and seen <= set(SPLIT.train)
    assert seen.isdisjoint(data.values[val][:, 1].tolist())
    fit, val = train_val_split(data, TrainConfig(val_by="row"))
    assert set(fit.tolist()).isdisjoint(val.tolist()) and len(fit) + len(val) == 2000
