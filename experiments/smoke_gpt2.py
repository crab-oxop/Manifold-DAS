"""Week 1 gate: a few pyvene training steps on real GPT-2, for every chart.

Task: make the model name the source run's month instead of the base run's.
This only checks that the plumbing trains; it is not evidence about geometry.
Usage (from the repo root): python -m experiments.smoke_gpt2 [--model gpt2] [--steps 15]
"""

import argparse
import itertools

import pyvene as pv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from manifold_das import (CircleTorusChart, CurvedSplineArcChart, Linear1DChart, LinearMDChart,
                          ManifoldDASIntervention, UnconstrainedMLPChart, contiguous_split, manifold_das_loss)
from tasks.base import TaskSpec, assert_aligned

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
CHARTS = {"linear1d": Linear1DChart, "linear2d": LinearMDChart, "circle": CircleTorusChart,
          "torus": lambda: CircleTorusChart(2), "spline2d": CurvedSplineArcChart, "mlp2d": UnconstrainedMLPChart}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--steps", type=int, default=15)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    model.requires_grad_(False)

    task = TaskSpec("months", contiguous_split(MONTHS, 7),
                    prompt=lambda m: f"The meeting is in {m}. Yes, the meeting is in",
                    prefix=lambda m: f"The meeting is in {m}")
    position = assert_aligned(tok.encode, task)
    ids = {m: torch.tensor(tok.encode(task.prompt(m))) for m in task.split.train}
    answer = {m: tok.encode(" " + m)[0] for m in task.split.train}
    with torch.no_grad():
        correct = sum(model(ids[m][None]).logits[0, -1].argmax().item() == answer[m] for m in ids)
        hidden = torch.stack([model(x[None], output_hidden_states=True).hidden_states[args.layer + 1][0, position]
                              for x in ids.values()])
    print(f"GPT-2 names the month without any intervention: {correct}/{len(ids)}")

    pairs = list(itertools.permutations(task.split.train, 2))[::3]  # 14 pairs keep this fast on CPU
    base = torch.stack([ids[b] for b, _ in pairs])
    source = torch.stack([ids[s] for _, s in pairs])
    y = torch.tensor([answer[s] for _, s in pairs])
    failed = []
    for name, make in CHARTS.items():
        torch.manual_seed(0)
        iv = ManifoldDASIntervention(model.config.n_embd, make())
        iv.init_from_pca(hidden)
        pv_model = pv.IntervenableModel(pv.IntervenableConfig(
            [{"layer": args.layer, "component": "block_output", "intervention": iv}]), model)
        opt = torch.optim.AdamW(iv.parameters(), lr=3e-3, weight_decay=0.0)
        losses = []
        for _ in range(args.steps + 1):
            opt.zero_grad()
            _, out = pv_model({"input_ids": base}, [{"input_ids": source}], {"sources->base": position})
            loss = manifold_das_loss(out.logits[:, -1], y, iv.chart)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(iv.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        ok = all(p.grad.isfinite().all() for p in iv.parameters()) and losses[-1] < losses[0]
        failed += [] if ok else [name]
        print(f"{name:9s} loss {losses[0]:.3f} -> {losses[-1]:.3f}  {'ok' if ok else 'FAILED'}", flush=True)
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
