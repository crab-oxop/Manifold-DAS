"""Shared interface for every coordinate chart."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class InvertibleChart(nn.Module, ABC):
    """An invertible map z [..., m] <-> c [..., m].

    The first `causal_dims` entries of c are swapped during an interchange
    intervention; the remaining entries always come from the base run.
    """

    ambient_dim: int
    causal_dims: int
    lipschitz_bound: float

    def __init__(self, ambient_dim: int, causal_dims: int, lipschitz_bound: float):
        super().__init__()
        if not 1 <= causal_dims <= ambient_dim:
            raise ValueError(f"need 1 <= causal_dims <= ambient_dim, got {causal_dims}, {ambient_dim}")
        if not lipschitz_bound >= 1.0:
            raise ValueError(f"lipschitz_bound must be >= 1, got {lipschitz_bound}")
        self.ambient_dim = ambient_dim
        self.causal_dims = causal_dims
        self.lipschitz_bound = float(lipschitz_bound)

    @abstractmethod
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map z [..., m] -> chart coords c [..., m]; c[..., :causal_dims] is swapped."""

    @abstractmethod
    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        """Map chart coords c [..., m] -> z [..., m]."""

    def fit(self, z_train: torch.Tensor) -> None:
        """Set data-dependent constants from V_train projections [N, m]. Never pass V_test."""

    def curvature_penalty(self) -> torch.Tensor:
        return torch.tensor(0.0)

    def in_box(self, z: torch.Tensor) -> torch.Tensor:
        """Boolean [...]: is each point inside the region where the chart can bend?"""
        return torch.ones(z.shape[:-1], dtype=torch.bool, device=z.device)


def finite_bound(L: float, cap: float = 1e3) -> float:
    """L = inf means "no cap"; the formulas still need a (very large) finite number."""
    return cap if math.isinf(L) else L
