# manifold-das

Distributed Alignment Search (DAS) asks which subspace of a network causally carries a concept, but
it can only swap *flat* coordinates. `manifold-das` extends [pyvene](https://github.com/stanfordnlp/pyvene)
with coordinates that live on circles, tori and curved arcs. Each chart is invertible and has a capped
ability to bend space, so it cannot fit just anything.

**Status: week 2 of 4.** The package and its three calibration controls work. The LLM experiments are not
built yet, so nothing here says how real language models compute.

## Can the method be trusted?

Accuracy (IIA) is how often swapping one coordinate changes the network's answer to exactly the right new
answer. "Unseen" means the swapped-in value never appeared in training. Means over 3 seeds of the chart fit,
on one trained and one random network.

| Control | Chart | Seen values | Unseen values |
|---|---|---|---|
| **Real circles**: network trained on (a + b) mod 113 | 1 straight line | 1.1% | 0.5% |
| | 4 flat coordinates | 21.0% | 8.0% |
| | **4 circles (4 angles)** | 97.2% | **89.2%** |
| **Straight line**, with curved decoys | 1 straight line | 99.2% | **98.7%** |
| | best curved chart | 98.9% | 98.2% |
| **Random network**, nothing to find | 4 circles, `L = 4` | 2.0% | **0.5%** |
| | uncapped MLP on the whole space | **91.4%** | 0.1% |

The charts find circles when they exist, gain nothing when the circuit is straight, and stay at chance
(0.9%) on a random network. The uncapped MLP shows why this matters: it "explains" a random network on the
values it was fitted to, and only unseen values expose it.

The four-circle score depends on the fit: its three seeds scored 74.2%, 94.0% and 99.4% on unseen values.

Reproduce with `python -m experiments.run_controls` (about 15 minutes on 4 CPU cores). Every run is in
[`results/controls.jsonl`](results/controls.jsonl).

## Install and check

```bash
pip install -e ".[dev]"
pytest -q
python -m experiments.smoke_gpt2   # a few training steps on real GPT-2
```

## Use

```python
import pyvene as pv
from manifold_das import CircleTorusChart, ManifoldDASIntervention

iv = ManifoldDASIntervention(embed_dim=768, chart=CircleTorusChart(n_circles=1, lipschitz_bound=2.0))
iv.init_from_pca(train_activations)      # [N, 768], training values only
model = pv.IntervenableModel(
    pv.IntervenableConfig([{"layer": 6, "component": "block_output", "intervention": iv}]), gpt2)
_, out = model({"input_ids": base}, [{"input_ids": source}], {"sources->base": position})
```

## Charts

| Chart | Swaps | Cap |
|---|---|---|
| `Linear1DChart` | 1 flat coordinate (ordinary DAS) | isometry |
| `LinearMDChart` | the whole flat subspace | isometry |
| `CircleTorusChart` | 1 or more angles, keeping radii | see below |
| `CurvedSplineArcChart` | 1 curved coordinate | stretches by at most `L`, shrinks by at most `1/L` |
| `UnconstrainedMLPChart` | 1 coordinate | none; negative control only |

## Where this differs from spec v1.0

- **Circle inverse** uses `sqrt(r^2 - 1e-4)`, undoing the `1e-4` added in the forward pass.
- **Circle bound.** An angle changes as `1/r`, so no global bound exists. `L` caps the whitening matrix to
  `[1/sqrt(L), sqrt(L)]`. The test compares wrapped angles at whitened radius 0.5 or more.
- **No circle warp.** The spec's Fourier warp cannot affect a swap, because `g^-1(g(angle)) = angle`, so it
  was removed. Only the subspace, centre and whitening matrix matter.
- **Spline bound.** Clamping knot slopes to `[1/L, L]` does not bound the spline between knots, nor the
  stretch from conditioning on other coordinates. Knots are clamped tighter, and the conditioning MLP
  shifts the spline with a capped slope instead of choosing its knots.
- **Spline units.** The spline bound holds in standardized coordinates (after dividing by training std).
- **Precision.** Round trips are within `1e-5` in float32 up to `L = 4`. With extreme parameters at larger
  `L`, float32 can slightly exceed that, so those cases are tested in float64.
- **MLP control** is an exactly invertible coupling network, so it differs from the real charts only in
  having no cap.
- **Positive control uses 4 circles.** The spec allows at most 2 and expects them to win by 20 points. The
  trained network spreads each number over 4 circles, so even an exact swap of its strongest 1, 2, 3 and 4
  circles scores 3%, 15%, 41% and 100%. Learned 1- and 2-circle charts reach 1% and 3%.
- **Positive control site.** The swap happens before attention. At operand a's position, nothing reads the
  "pre-MLP" activations the spec names, so a swap there cannot change the answer.
- **Random control.** The spec's 2- and 3-dimensional MLP cannot cheat here: it stays near chance. Cheating is
  reproduced with an MLP over the whole residual stream at "=", using 8 values of b. The capped charts are
  tested on those same pairs, and at the positive control's site.
