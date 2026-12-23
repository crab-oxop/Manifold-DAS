# manifold-das

Distributed Alignment Search (DAS) asks which subspace of a network causally carries a concept, but
it can only swap *flat* coordinates. `manifold-das` extends [pyvene](https://github.com/stanfordnlp/pyvene)
with coordinates that live on circles, tori and curved arcs. Each chart is invertible and has a capped
ability to bend space, so it cannot fit just anything.

**Status: week 1 of 4.** The charts, intervention, losses and splits work. The calibration controls
(modular addition, linear circuit, random network) and the LLM experiments are not built yet, so there
are no scientific results here.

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
| `CircleTorusChart` | 1 or 2 angles, keeping radii | see below |
| `CurvedSplineArcChart` | 1 curved coordinate | stretches by at most `L`, shrinks by at most `1/L` |
| `UnconstrainedMLPChart` | 1 coordinate | none; negative control only |

## Where this differs from spec v1.0

- **Circle inverse** uses `sqrt(r^2 - 1e-4)`, undoing the `1e-4` added in the forward pass.
- **Circle bound.** An angle changes as `1/r`, so no global bound exists. `L` caps each part (the whitening
  matrix to `[1/sqrt(L), sqrt(L)]`, the warp slope to `[1/L, 2 - 1/L]`). The test compares wrapped angles
  at whitened radius 0.5 or more, where angles stretch by at most 2x more.
- **Circle warp.** The Fourier warp cannot affect a swap, because `g^-1(g(angle)) = angle`. It is kept to
  match the spec, but only the subspace, centre and whitening matrix affect accuracy.
- **Spline bound.** Clamping knot slopes to `[1/L, L]` does not bound the spline between knots, nor the
  stretch from conditioning on other coordinates. Knots are clamped tighter, and the conditioning MLP
  shifts the spline with a capped slope instead of choosing its knots.
- **Spline units.** The spline bound holds in standardized coordinates (after dividing by training std).
- **Precision.** Round trips are within `1e-5` in float32 up to `L = 4`. With extreme parameters at larger
  `L`, float32 can slightly exceed that, so those cases are tested in float64.
- **MLP control** is an exactly invertible coupling network, so it differs from the real charts only in
  having no cap.
