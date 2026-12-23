"""Negative control: a two-layer network whose decision variable is provably one straight line.

Layer 1 writes each input to a hidden vector
    h(x) = v * w + bend * ((v^2 - 1/3) * w2 + sin(3 v) * w3) + noise in the other directions
and layer 2 answers 1[w.h(x1) + w.h(x2) > tau]. All directions are orthonormal, so only w
matters. The bent directions make the activations LOOK curved while never being read: a method
that reports a manifold here is being fooled by visible geometry.
"""

from __future__ import annotations

import torch

from manifold_das.splits import ValueSplit
from manifold_das.trainer import InterchangeSet


class LinearCircuit:
    def __init__(self, d: int = 32, tau: float = 0.0, gain: float = 20.0, bend: float = 1.0, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.basis = torch.linalg.qr(torch.randn(d, d, generator=g))[0]  # columns are directions
        self.w, self.tau, self.gain, self.bend = self.basis[:, 0], tau, gain, bend

    def hidden(self, v: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        """v [N] -> h [N, d]."""
        curve = torch.stack([v, self.bend * (v**2 - 1 / 3), self.bend * torch.sin(3 * v)], 1)
        noise = 0.3 * torch.randn(len(v), self.basis.shape[0] - 3, generator=g)
        return torch.cat([curve, noise], 1) @ self.basis.T

    def output(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        """Logits [N, 2] for the answers 0 and 1."""
        s = self.gain * ((h1 + h2) @ self.w - self.tau)
        return torch.stack([torch.zeros_like(s), s], 1)


def make_pairs(net: LinearCircuit, split: ValueSplit, kind: str, n: int, seed: int) -> InterchangeSet:
    """Swap input 1. Values are integers 0..100, mapped to [-1, 1]. Half the pairs change the answer."""
    g = torch.Generator().manual_seed(seed)
    values = torch.tensor(split.pairs(kind))
    pick = values[torch.randint(len(values), (20 * n,), generator=g)]
    v_base, v_src = (pick.float() / 50 - 1).unbind(1)
    v2 = 2 * torch.rand(len(pick), generator=g) - 1
    y_base, y_cf = ((v + v2 > net.tau).long() for v in (v_base, v_src))
    changed, same = (y_base != y_cf).nonzero()[:, 0], (y_base == y_cf).nonzero()[:, 0]
    keep = torch.cat([changed[: n // 2], same[: n - n // 2]])
    if len(keep) < n:
        raise ValueError("not enough pairs of each kind; raise the oversampling factor")
    h1, src, h2 = (net.hidden(v[keep], g) for v in (v_base, v_src, v2))
    return InterchangeSet(h1, src, y_base[keep], y_cf[keep], pick[keep],
                          lambda h, i: net.output(h, h2[i]))
