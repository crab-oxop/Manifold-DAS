import math

import torch

from manifold_das import (CircleTorusChart, CurvedSplineArcChart, Linear1DChart, LinearMDChart,
                          UnconstrainedMLPChart)

BOUNDS = [1.0, 1.5, 2.0, 4.0, 8.0]
CHARTS = {"linear1d": Linear1DChart, "linear2d": lambda: LinearMDChart(2), "linear3d": lambda: LinearMDChart(3)}
for _L in [*BOUNDS, math.inf]:
    CHARTS[f"circle-L{_L}"] = lambda L=_L: CircleTorusChart(1, L)
    CHARTS[f"torus-L{_L}"] = lambda L=_L: CircleTorusChart(2, L)
    CHARTS[f"spline2d-L{_L}"] = lambda L=_L: CurvedSplineArcChart(2, L)
    CHARTS[f"spline3d-L{_L}"] = lambda L=_L: CurvedSplineArcChart(3, L)
CHARTS["torus4"] = lambda: CircleTorusChart(4, 2.0)
CHARTS["mlp2d"] = lambda: UnconstrainedMLPChart(2)
CHARTS["mlp3d"] = lambda: UnconstrainedMLPChart(3)


def scramble(chart, seed, std=1.0):
    """Move every parameter well away from its near-identity start."""
    g = torch.Generator().manual_seed(seed)
    # The control has no cap, so large random weights would only test float overflow.
    scale = 0.05 * std if isinstance(chart, UnconstrainedMLPChart) else std
    with torch.no_grad():
        for p in chart.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return chart
