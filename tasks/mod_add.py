"""Positive control: a one-layer transformer that computes (a + b) mod 113.

Trained this way, networks are known to place a and b on circles (Nanda et al., 2023),
so a circle chart has something real to find.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from manifold_das.splits import ValueSplit
from manifold_das.trainer import InterchangeSet

P = 113


class ModAddTransformer(nn.Module):
    """Tokens [a, b, "="] -> logits over 0..p-1, read at "=". No LayerNorm, as in Nanda et al."""

    def __init__(self, p: int = P, d: int = 128, heads: int = 4, d_mlp: int = 512):
        super().__init__()
        self.p, self.heads = p, heads
        self.embed = nn.Parameter(torch.randn(p + 1, d) / d**0.5)
        self.pos = nn.Parameter(torch.randn(3, d) / d**0.5)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.mlp = nn.Sequential(nn.Linear(d, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d))
        self.unembed = nn.Linear(d, p, bias=False)
        for layer in (self.q, self.k, self.v, self.o, self.unembed):
            nn.init.normal_(layer.weight, std=d**-0.5)

    def resid_pre(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """[B], [B] -> residual stream entering the layer, [B, 3, d]."""
        return F.embedding(torch.stack([a, b, torch.full_like(a, self.p)], 1), self.embed) + self.pos

    def resid_mid(self, h: torch.Tensor) -> torch.Tensor:
        """[B, 3, d] -> residual stream at "=" after attention, before the MLP, [B, d]."""
        B, T, d = h.shape
        q = self.q(h[:, -1]).view(B, 1, self.heads, -1)
        k, v = (f(h).view(B, T, self.heads, -1) for f in (self.k, self.v))  # [B, 3, heads, d/heads]
        att = ((q * k).sum(-1, keepdim=True) / k.shape[-1] ** 0.5).softmax(1)
        return h[:, -1] + self.o((att * v).sum(1).reshape(B, d))

    def from_mid(self, x: torch.Tensor) -> torch.Tensor:
        """[B, d] -> logits [B, p]."""
        return self.unembed(x + self.mlp(x))

    def from_resid(self, h: torch.Tensor) -> torch.Tensor:
        """[B, 3, d] -> logits [B, p], read at "="."""
        return self.from_mid(self.resid_mid(h))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.from_resid(self.resid_pre(a, b))


def all_pairs(p: int = P) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cartesian_prod(torch.arange(p), torch.arange(p)).unbind(1)


def train_mod_add(seed: int = 0, max_steps: int = 30000, target: float = 0.99, extra_steps: int = 2000,
                  frac: float = 0.4, wd: float = 1.0, verbose: bool = False) -> tuple[ModAddTransformer, float]:
    """Full-batch AdamW until held-out accuracy passes `target`, then `extra_steps` more
    so weight decay can remove leftover memorization. Returns (frozen model, test accuracy)."""
    torch.manual_seed(seed)
    model = ModAddTransformer()
    a, b = all_pairs()
    y = (a + b) % P
    order = torch.randperm(len(a))
    train, test = order[: int(frac * len(a))], order[int(frac * len(a)):]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))
    stop_at, acc = max_steps, 0.0
    for step in range(max_steps + 1):
        if step % 250 == 0:
            with torch.no_grad():
                acc = (model(a[test], b[test]).argmax(-1) == y[test]).float().mean().item()
            if verbose:
                print(step, round(acc, 4), flush=True)
            if acc > target and stop_at == max_steps:
                stop_at = min(max_steps, step + extra_steps)
            if step >= stop_at:
                break
        loss = F.cross_entropy(model(a[train], b[train]), y[train])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval().requires_grad_(False), acc


def frequency_power(model: ModAddTransformer) -> torch.Tensor:
    """Fraction of number-embedding variance at each Fourier frequency 1..p//2."""
    E = model.embed[: model.p]
    power = torch.fft.rfft(E - E.mean(0), dim=0).abs().square().sum(1)[1:]
    return power / power.sum()


def make_pairs(model: ModAddTransformer, split: ValueSplit, kind: str, n: int, seed: int,
               site: str = "operand", b_values: tuple[int, ...] | None = None) -> InterchangeSet:
    """n random rows (base a, b; source a', b'); the counterfactual answer is a' + b.

    site="operand": the residual stream at a's position, entering the layer. The spec says
    "pre-MLP", but after the only attention layer nothing reads that position again, so a
    swap there could never change the answer.
    site="answer": the pre-MLP residual stream at "=", where a and b are already mixed. Only
    here can any map, however flexible, make a random network give chosen answers.
    b_values limits b and b' (default: every residue).
    """
    g = torch.Generator().manual_seed(seed)
    values = torch.tensor(split.pairs(kind))
    a, a_src = values[torch.randint(len(values), (n,), generator=g)].unbind(1)
    bs = torch.tensor(b_values if b_values is not None else range(model.p))
    b, b_src = bs[torch.randint(len(bs), (2, n), generator=g)]
    h, src = model.resid_pre(a, b), model.resid_pre(a_src, b_src)
    y_base, y_cf = (a + b) % model.p, (a_src + b) % model.p
    ids = torch.stack([a, a_src], 1)
    if site == "answer":
        return InterchangeSet(model.resid_mid(h), model.resid_mid(src), y_base, y_cf, ids,
                              lambda h_new, i: model.from_mid(h_new))
    if site != "operand":
        raise ValueError(f"unknown site {site!r}")
    return InterchangeSet(h[:, 0], src[:, 0], y_base, y_cf, ids,
                          lambda h_new, i: model.from_resid(torch.cat([h_new[:, None], h[i, 1:]], 1)))


@torch.no_grad()
def frequency_swap_iia(model: ModAddTransformer, max_circles: int = 6, n: int = 5000) -> list[float]:
    """IIA from exactly swapping the network's strongest 1, 2, ... number circles.

    Uses the known Fourier planes rather than learning them, so it shows how many circles
    the network needs, and roughly how well a chart with that many could do.
    """
    E = model.embed[: model.p]
    F_all = torch.fft.rfft(E - E.mean(0), dim=0)
    top = frequency_power(model).topk(max_circles).indices + 1
    a, a_src, b = torch.randint(model.p, (3, n), generator=torch.Generator().manual_seed(0))
    out = []
    for k in range(1, max_circles + 1):
        kept = torch.zeros_like(F_all)
        kept[top[:k]] = F_all[top[:k]]
        circles = torch.fft.irfft(kept, n=model.p, dim=0)  # [p, d]
        h = model.resid_pre(a, b)
        h[:, 0] += circles[a_src] - circles[a]
        out.append((model.from_resid(h).argmax(-1) == (a_src + b) % model.p).float().mean().item())
    return out
