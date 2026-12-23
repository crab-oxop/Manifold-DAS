"""The pyvene intervention: swap chart coordinates inside a low-rank subspace."""

from __future__ import annotations

import pyvene as pv
import torch
import torch.nn as nn

from .charts.base import InvertibleChart


class ManifoldDASIntervention(pv.TrainableIntervention):
    """h_new = h_base + U (Phi^-1(mix(Phi(U^T h_src), Phi(U^T h_base))) - U^T h_base)."""

    def __init__(self, embed_dim: int, chart: InvertibleChart, **kwargs):
        super().__init__(embed_dim=embed_dim, **kwargs)
        self.chart = chart
        self.proj = nn.utils.parametrizations.orthogonal(
            nn.Linear(embed_dim, chart.ambient_dim, bias=False)
        )

    @property
    def U(self) -> torch.Tensor:
        """[d, m] with U^T U = I_m."""
        return self.proj.weight.T.float()

    @torch.no_grad()
    def init_from_pca(self, h_train: torch.Tensor) -> None:
        """Point U at the top-m principal directions, then fit the chart. V_train [N, d] only."""
        h = h_train.float()
        _, _, Vh = torch.linalg.svd(h - h.mean(0), full_matrices=False)
        self.proj.weight = Vh[: self.chart.ambient_dim].to(self.proj.weight)
        self.chart.fit(h @ self.U)

    def forward(self, base: torch.Tensor, source: torch.Tensor = None, subspaces=None, **kwargs):
        # Chart maths always runs in float32, even when the frozen LLM is in half precision.
        with torch.autocast(base.device.type, enabled=False):
            U = self.U
            b, s = base.float(), source.float()                    # [..., d]
            z_b, z_s = b @ U, s @ U                                # [..., m]
            c_b, c_s = self.chart(z_b), self.chart(z_s)
            k = self.chart.causal_dims
            z_new = self.chart.inverse(torch.cat([c_s[..., :k], c_b[..., k:]], dim=-1))
            # Same as h_perp + z_new U^T, but adding only the change avoids
            # subtracting and re-adding a large h_perp in floating point.
            return (b + (z_new - z_b) @ U.T).to(base.dtype)

    def __str__(self):
        return f"ManifoldDASIntervention({type(self.chart).__name__})"
