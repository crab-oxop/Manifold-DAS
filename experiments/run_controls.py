"""Week 2 gate: can the method be trusted? Exits non-zero if any control fails.

1. positive: a modular-addition network that really uses circles.
2. linear:   a circuit that reads one straight direction, with curved but unused activations.
3. random:   an untrained network, where any success is cheating.

Usage (from the repo root): python -m experiments.run_controls [--seeds 3] [--out results]
"""

import argparse
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

import torch

from manifold_das import (CircleTorusChart, CurvedSplineArcChart, Linear1DChart, LinearMDChart,
                          UnconstrainedMLPChart, contiguous_split, hole_and_tail_split)
from manifold_das.metrics import EvalReport
from manifold_das.trainer import TrainConfig, evaluate, fit_chart
from tasks import linear_control, mod_add

CHARTS = {
    "linear1d": Linear1DChart,
    "flat4d": lambda: LinearMDChart(4),
    "flat8d": lambda: LinearMDChart(8),
    "circle1-L2": lambda: CircleTorusChart(1, 2.0), "circle1-L4": lambda: CircleTorusChart(1, 4.0),
    "circle2-L2": lambda: CircleTorusChart(2, 2.0),
    "circle4-L2": lambda: CircleTorusChart(4, 2.0), "circle4-L4": lambda: CircleTorusChart(4, 4.0),
    "spline2d-L2": lambda: CurvedSplineArcChart(2, 2.0), "spline2d-L4": lambda: CurvedSplineArcChart(2, 4.0),
    "spline3d-L4": lambda: CurvedSplineArcChart(3, 4.0),
    "mlp2d": UnconstrainedMLPChart,
    # The whole 128-d residual stream, half of it swapped: the unrestricted map of Sutter et al.
    "mlp-full": lambda: UnconstrainedMLPChart(128, causal_dims=64, width=512),
}
# Every fit in the first two controls gets 8 starts, compared on held-out training values.
# One start is a gamble even for a straight line, which can settle on a tilted direction that
# mixes in a decoy (OOD 87% instead of 99%). An unlucky baseline would look like a gain from curvature.
LINEAR_CONFIG = TrainConfig(random_restarts=7)
POSITIVE_CONFIG = TrainConfig(epochs=60, patience=15, random_restarts=7)
# Cheating means doing well on values already seen, so this control must not select against it.
ROW_CONFIG = TrainConfig(val_by="row")
FULL_MLP_CONFIG = TrainConfig(batch_size=512, epochs=32, patience=32, random_restarts=0, val_by="row")
MOD_SPLIT = contiguous_split(range(mod_add.P), 68)
LINEAR_SPLIT = hole_and_tail_split(range(101), (35, 54), 80)
FEW_B = tuple(range(0, mod_add.P, 15))  # 8 values: few enough pairs for a lookup table to memorize
KINDS = ("in_dist", "ood_source", "ood_both")

JOBS = (
    [("positive", c) for c in ("linear1d", "flat4d", "flat8d", "circle1-L2", "circle2-L2", "circle4-L2")]
    + [("linear", c) for c in ("linear1d", "circle1-L2", "spline2d-L2", "spline2d-L4", "spline3d-L4")]
    + [("random-operand", c) for c in ("linear1d", "circle4-L4", "spline3d-L4", "mlp2d")]
    + [("random-answer", c) for c in ("linear1d", "circle4-L4", "spline3d-L4", "mlp2d", "mlp-full")]
)


@lru_cache(maxsize=None)
def network(name: str, checkpoint: str):
    if name == "linear":
        return linear_control.LinearCircuit()
    torch.manual_seed(123)
    model = mod_add.ModAddTransformer()
    if name == "positive":
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    return model.eval().requires_grad_(False)


@lru_cache(maxsize=None)
def datasets(control: str, checkpoint: str):
    """[train, in-distribution, OOD source, OOD both]; every chart sees the same rows."""
    net = network(control, checkpoint)
    kinds = ("in_dist",) + KINDS
    if control == "linear":
        return [linear_control.make_pairs(net, LINEAR_SPLIT, k, 3000, i) for i, k in enumerate(kinds)]
    extra = {"site": "answer", "b_values": FEW_B} if control == "random-answer" else {}
    n_train = 16000 if control == "random-answer" else 4000
    return [mod_add.make_pairs(net, MOD_SPLIT, k, n_train if i == 0 else 3000, i, **extra)
            for i, k in enumerate(kinds)]


def config(control: str, chart: str) -> TrainConfig:
    if chart == "mlp-full":
        return FULL_MLP_CONFIG
    return {"positive": POSITIVE_CONFIG, "linear": LINEAR_CONFIG, "random-answer": ROW_CONFIG}.get(control, TrainConfig())


def run_job(job: tuple[str, str, int, str]) -> EvalReport:
    control, chart, seed, checkpoint = job
    torch.set_num_threads(1)
    start = time.time()
    train, *evals = datasets(control, checkpoint)
    iv = fit_chart(CHARTS[chart], train, seed, config(control, chart))
    report = evaluate(iv, *evals, chart_name=chart, model_name=control, task_name=control, seed=seed)
    print(f"{control:15s} {chart:12s} seed {seed}  in-dist {report.in_dist_iia:.3f}  "
          f"OOD {report.ood_iia:.3f}  ({time.time() - start:.0f}s)", flush=True)
    return report


def check(reports: list[EvalReport]) -> list[tuple[bool, str]]:
    """Every gate as (passed, sentence). Accuracies are seed means, in percent."""
    def mean(control: str, chart: str, field: str = "ood_iia") -> float:
        rows = [getattr(r, field) for r in reports if (r.model_name, r.chart_name) == (control, chart)]
        return 100 * sum(rows) / len(rows)

    circles, one, flat4 = (mean("positive", c) for c in ("circle4-L2", "linear1d", "flat4d"))
    gates = [
        (circles - one >= 20, f"positive: four circles {circles:.1f}% vs one line {one:.1f}% (need +20)"),
        (circles - flat4 >= 20, f"positive: four circles {circles:.1f}% vs four flat coordinates {flat4:.1f}% (need +20)"),
    ]
    line = mean("linear", "linear1d")
    gates.append((line >= 95, f"linear: one line {line:.1f}% (need 95)"))
    for control, chart in JOBS:
        ood = mean(control, chart)
        if control == "linear" and chart != "linear1d":
            gates.append((ood - line <= 2, f"linear: {chart} lift {ood - line:+.1f} (need at most +2)"))
        if control.startswith("random") and not chart.startswith("mlp"):
            chance = 100 / mod_add.P
            gates.append((abs(ood - chance) <= 3, f"{control}: {chart} OOD {ood:.1f}% (chance {chance:.1f}, need within 3)"))
    cheat = mean("random-answer", "mlp-full", "in_dist_iia")
    gates.append((cheat >= 80, f"random-answer: uncapped MLP cheats in-distribution, {cheat:.1f}% (need 80)"))
    return gates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/mod_add.pt"))
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print("training the modular-addition network (about 5 minutes)...", flush=True)
        model, acc = mod_add.train_mod_add(seed=0)
        if acc <= 0.99:
            raise SystemExit(f"the network only reached {acc:.1%} on held-out pairs; the controls need more than 99%")
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
    ckpt = str(args.checkpoint)
    net = network("positive", ckpt)
    a, b = mod_add.all_pairs()
    print(f"modular-addition accuracy on all pairs: {(net(a, b).argmax(-1) == (a + b) % net.p).float().mean():.4f}")
    print("accuracy after exactly swapping its strongest 1..6 circles:",
          [round(x, 3) for x in mod_add.frequency_swap_iia(net)], flush=True)

    # Slowest first, so that no worker is left alone with a long job at the end.
    order = ["mlp-full", "circle4-L4", "circle4-L2", "spline3d-L4", "spline2d-L4", "spline2d-L2"]
    jobs = [(control, chart, seed, ckpt) for seed in range(args.seeds) for control, chart in JOBS]
    jobs.sort(key=lambda j: order.index(j[1]) if j[1] in order else len(order))
    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        reports = pool.map(run_job, jobs, chunksize=1)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "controls.jsonl").write_text("".join(r.to_json() + "\n" for r in reports))
    gates = check(reports)
    print()
    for passed, sentence in gates:
        print("PASS" if passed else "FAIL", sentence)
    spec = {r.chart_name: r for r in reports if r.model_name == "positive" and r.seed == 0}
    print("NOTE the spec's own positive control allows at most 2 circles and is not met: "
          f"1 circle {spec['circle1-L2'].ood_iia:.1%}, 2 circles {spec['circle2-L2'].ood_iia:.1%} (seed 0)")
    if not all(passed for passed, _ in gates):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
