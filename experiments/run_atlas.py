"""Week 3: which charts explain how a language model stores months, hours, counts, numbers and years?

For each task: (1) keep prompts the model answers correctly, and skip the task below
--min-accuracy; (2) scan layers with a flat 3-D chart; (3) at the best layers, fit every
chart for every seed. Layers are chosen on training values only, never on the test values.
Finished fits are saved line by line and skipped on restart, so an interrupted run resumes.

Usage (from the repo root):
  python -m experiments.run_atlas --model Qwen/Qwen2.5-1.5B
  python -m experiments.run_atlas --model Qwen/Qwen2.5-1.5B --random-init   # after the line above
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from manifold_das import (CircleTorusChart, CurvedSplineArcChart, Linear1DChart, LinearMDChart,
                          UnconstrainedMLPChart)
from manifold_das.caching import cache_layers, decoder_parts
from manifold_das.trainer import InterchangeSet, TrainConfig, evaluate, fit_chart, score
from tasks import LLM_TASKS
from tasks.base import encode_task, sample_pairs

BOUNDS = (1.0, 1.5, 2.0, 4.0, 8.0, math.inf)
CORE = {
    "linear1d": Linear1DChart, "flat2d": lambda: LinearMDChart(2), "flat4d": lambda: LinearMDChart(4),
    "circle1-L2.0": lambda: CircleTorusChart(1, 2.0), "circle4-L2.0": lambda: CircleTorusChart(4, 2.0),
    "spline2d-L2.0": lambda: CurvedSplineArcChart(2, 2.0), "mlp2d": UnconstrainedMLPChart,
}
SWEEP = {f"{name}-L{L}": (lambda make=make, L=L: make(L))
         for L in BOUNDS for name, make in (("circle1", lambda L: CircleTorusChart(1, L)),
                                            ("spline2d", lambda L: CurvedSplineArcChart(2, L)))}
CHARTS = {**CORE, **SWEEP}  # core charts first, so a run that is cut short is still useful
SCAN_CONFIG = TrainConfig(epochs=10, patience=4, random_restarts=0)
FIT_CONFIG = TrainConfig(epochs=20, patience=5, random_restarts=2)
# The flat baselines get more starts, so that a gain from curvature cannot come from an unlucky baseline.
FLAT_CONFIG = TrainConfig(epochs=20, patience=5, random_restarts=5)


def load(name: str, random_init: bool, device: str, dtype: torch.dtype) -> torch.nn.Module:
    if random_init:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return model.to(device).eval().requires_grad_(False)


def full_swap_iia(data: InterchangeSet) -> float:
    """Accuracy when the whole activation is swapped: the ceiling for this position and layer."""
    hits = sum((data.run(data.h_src[i], i).argmax(-1) == data.y_cf[i]).sum().item()
               for i in torch.arange(len(data)).split(256))
    return hits / len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", nargs="+", default=list(LLM_TASKS), choices=list(LLM_TASKS))
    parser.add_argument("--charts", nargs="+", default=list(CHARTS), choices=list(CHARTS))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--random-init", action="store_true", help="untrained weights, same prompts and layers")
    parser.add_argument("--layer-step", type=int, default=3)
    parser.add_argument("--top-layers", type=int, default=2)
    parser.add_argument("--train-pairs", type=int, default=1500)
    parser.add_argument("--eval-pairs", type=int, default=500)
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--accuracy-only", action="store_true", help="stop after the accuracy filter")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--out", type=Path, default=Path("results/atlas"))
    parser.add_argument("--stop-at", type=float, default=math.inf, help="Unix time after which no new fit starts")
    args = parser.parse_args()

    # float16 can overflow in Gemma-2, and its small gradients can vanish; bfloat16 does neither.
    dtype = getattr(torch, args.dtype or ("bfloat16" if args.device.startswith("cuda") else "float32"))
    short = Path(args.model).name
    args.out.mkdir(parents=True, exist_ok=True)
    label = f"random-{short}" if args.random_init else short
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load(args.model, args.random_init, args.device, dtype)
    n_blocks = len(decoder_parts(model)[0])

    for name in args.tasks:
        start = time.time()
        meta_path = args.out / f"{short}_{name}_meta.json"
        log_path = args.out / f"{label}_{name}.jsonl"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        enc = encode_task(LLM_TASKS[name](), tokenizer.encode)
        if "kept" not in meta:
            if args.random_init:
                print(f"{name}: run the trained model first; its prompts and layers are reused")
                continue
            _, top = cache_layers(model, enc.ids, enc.last, [])
            right = top.cpu() == enc.answers
            meta = {"model": args.model, "accuracy": right.float().mean().item(), "kept": right.nonzero()[:, 0].tolist()}
            meta_path.write_text(json.dumps(meta))
        print(f"{name}: {short} answers {meta['accuracy']:.1%} of {len(enc.answers)} prompts correctly", flush=True)
        if args.accuracy_only:
            continue
        if meta["accuracy"] < args.min_accuracy:
            print(f"{name}: skipped, below {args.min_accuracy:.0%}")
            continue
        keep = torch.zeros(len(enc.answers), dtype=torch.bool)
        keep[meta["kept"]] = True
        try:
            pairs = sample_pairs(enc, keep, args.train_pairs, args.eval_pairs)
        except ValueError as error:
            print(f"skipped: {error}")
            continue

        if "layers" not in meta:
            if args.random_init:
                print(f"{name}: finish the trained model's layer scan first")
                continue
            scan = []
            for layer in range(0, n_blocks - 1, args.layer_step):
                cache = cache_layers(model, enc.ids, enc.last, [layer])[0][layer]
                train, seen = (pairs[k].at_layer(enc, cache) for k in ("train", "in_dist"))
                iv = fit_chart(lambda: LinearMDChart(3), train, 0, SCAN_CONFIG)
                scan.append({"layer": layer, "flat3d_in_dist": score(iv, seen)[0], "full_swap_in_dist": full_swap_iia(seen)})
                print(f"  layer {layer:2d}: flat 3-D {scan[-1]['flat3d_in_dist']:.3f}, "
                      f"whole activation {scan[-1]['full_swap_in_dist']:.3f}", flush=True)
            best = sorted(scan, key=lambda r: -r["flat3d_in_dist"])[: args.top_layers]
            meta |= {"scan": scan, "layers": sorted(r["layer"] for r in best)}
            meta_path.write_text(json.dumps(meta))

        lines = log_path.read_text().splitlines() if log_path.exists() else []
        done = {(r["layer"], r["chart_name"], r["seed"]) for r in map(json.loads, lines)}
        for layer in meta["layers"]:
            cache = cache_layers(model, enc.ids, enc.last, [layer])[0][layer]
            sets = {k: p.at_layer(enc, cache) for k, p in pairs.items()}
            for chart in args.charts:
                for seed in range(args.seeds):
                    if (layer, chart, seed) in done:
                        continue
                    if time.time() > args.stop_at:
                        print("time limit reached; run the same command again to continue")
                        return
                    t = time.time()
                    iv = fit_chart(CHARTS[chart], sets["train"], seed,
                                   FLAT_CONFIG if chart.startswith(("linear", "flat")) else FIT_CONFIG)
                    report = evaluate(iv, sets["in_dist"], sets["ood_source"], sets["ood_both"], chart_name=chart,
                                      model_name=label, task_name=name, layer=layer, seed=seed)
                    with log_path.open("a") as f:
                        f.write(report.to_json() + "\n")
                    print(f"  layer {layer:2d} {chart:14s} seed {seed}  in-dist {report.in_dist_iia:.3f}  "
                          f"OOD {report.ood_iia:.3f}  KL {report.off_target_kl:.2f}  ({time.time() - t:.0f}s)", flush=True)
        print(f"{name}: done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
