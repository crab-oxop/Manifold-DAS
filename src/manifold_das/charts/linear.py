"""Flat baselines: the identity chart on a learned subspace is ordinary DAS."""

import torch

from .base import InvertibleChart


class _IdentityChart(InvertibleChart):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z

    def inverse(self, c: torch.Tensor) -> torch.Tensor:
        return c


class Linear1DChart(_IdentityChart):
    """m = k = 1: exact one-dimensional orthogonal DAS."""

    def __init__(self):
        super().__init__(ambient_dim=1, causal_dims=1, lipschitz_bound=1.0)


class LinearMDChart(_IdentityChart):
    """m = k: swaps the whole flat subspace. Capacity ceiling for the 1-DOF charts."""

    def __init__(self, ambient_dim: int = 2):
        super().__init__(ambient_dim, causal_dims=ambient_dim, lipschitz_bound=1.0)
