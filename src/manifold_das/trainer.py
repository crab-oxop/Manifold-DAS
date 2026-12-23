"""Train one chart on interchange pairs and score it on held-out values."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .charts.base import InvertibleChart
from .intervention import ManifoldDASIntervention
from .losses import manifold_das_loss, off_target_kl
from .metrics import EvalReport, iia


@dataclass
class InterchangeSet:
    """Cached activations at the intervention site, plus how to finish the forward pass."""

    h_base: torch.Tensor                                        # [N, d]
    h_src: torch.Tensor                                         # [N, d]
    y_base: torch.Tensor                                        # [N] what the task says without a swap
    y_cf: torch.Tensor                                          # [N] what it says after the swap
    run: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]   # (h_new [B, d], row index [B]) -> logits

    def __len__(self) -> int:
        return len(self.y_cf)

    def subset(self, idx: torch.Tensor) -> "InterchangeSet":
        return InterchangeSet(self.h_base[idx], self.h_src[idx], self.y_base[idx], self.y_cf[idx],
                              lambda h, i: self.run(h, idx[i]))


@dataclass
class TrainConfig:
    lr: float = 3e-3
    epochs: int = 30
    batch_size: int = 64
    patience: int = 6            # epochs without a better validation loss
    val_fraction: float = 0.15   # cut from the training pairs, never from test values
    random_restarts: int = 2     # on top of one start from PCA
    lambda_curv: float = 1e-3
    lambda_kl: float = 0.0


@torch.no_grad()
def swapped_logits(iv: ManifoldDASIntervention, data: InterchangeSet, batch: int = 4096) -> torch.Tensor:
    return torch.cat([data.run(iv(data.h_base[i], data.h_src[i]), i)
                      for i in torch.arange(len(data)).split(batch)])


def _fit_once(iv: ManifoldDASIntervention, train: InterchangeSet, val: InterchangeSet,
              cfg: TrainConfig) -> float:
    """Train in place, keep the best-validation weights, and return that validation loss."""
    opt = torch.optim.AdamW(iv.parameters(), lr=cfg.lr, weight_decay=0.0)
    steps = cfg.epochs * -(-len(train) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    val_loss = lambda: torch.nn.functional.cross_entropy(swapped_logits(iv, val), val.y_cf).item()
    best, best_state, stale = val_loss(), copy.deepcopy(iv.state_dict()), 0
    for _ in range(cfg.epochs):
        for i in torch.randperm(len(train)).split(cfg.batch_size):
            logits = train.run(iv(train.h_base[i], train.h_src[i]), i)
            with torch.no_grad():
                base_logits = train.run(train.h_base[i], i) if cfg.lambda_kl else None
            loss = manifold_das_loss(logits, train.y_cf[i], iv.chart, base_logits, train.y_base[i],
                                     cfg.lambda_curv, cfg.lambda_kl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(iv.parameters(), 1.0)
            opt.step()
            sched.step()
        now = val_loss()
        if now < best - 1e-4:
            best, best_state, stale = now, copy.deepcopy(iv.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    iv.load_state_dict(best_state)
    return best


def fit_chart(make_chart: Callable[[], InvertibleChart], train: InterchangeSet, seed: int = 0,
              cfg: TrainConfig | None = None) -> ManifoldDASIntervention:
    """Best of one PCA start and `random_restarts` random subspaces, chosen on validation loss."""
    cfg = cfg or TrainConfig()
    torch.manual_seed(seed)
    order = torch.randperm(len(train))
    n_val = max(1, int(cfg.val_fraction * len(train)))
    val, fit = train.subset(order[:n_val]), train.subset(order[n_val:])
    h = torch.cat([fit.h_base, fit.h_src])
    runs = []
    for start in range(1 + cfg.random_restarts):
        iv = ManifoldDASIntervention(h.shape[1], make_chart())
        if start == 0:
            iv.init_from_pca(h)
        else:
            iv.chart.fit((h @ iv.U).detach())
        runs.append((_fit_once(iv, fit, val, cfg), start, iv))
    return min(runs)[2]


@torch.no_grad()
def evaluate(iv: ManifoldDASIntervention, in_dist: InterchangeSet, ood_source: InterchangeSet,
             ood_both: InterchangeSet, *, chart_name: str, model_name: str, task_name: str,
             layer: int = 0, seed: int = 0) -> EvalReport:
    logits = swapped_logits(iv, ood_source)
    rows = torch.arange(len(ood_source))
    kl = off_target_kl(ood_source.run(ood_source.h_base, rows), logits,
                       torch.stack([ood_source.y_base, ood_source.y_cf], 1))
    chart = iv.chart
    return EvalReport(
        model_name=model_name, task_name=task_name, layer=layer, chart_name=chart_name,
        ambient_dim=chart.ambient_dim, causal_dims=chart.causal_dims, lipschitz_L=chart.lipschitz_bound,
        seed=seed, in_dist_iia=iia(swapped_logits(iv, in_dist), in_dist.y_cf),
        ood_iia=iia(logits, ood_source.y_cf), ood_both_iia=iia(swapped_logits(iv, ood_both), ood_both.y_cf),
        off_target_kl=kl.item(),
        ood_in_box_fraction=chart.in_box(ood_source.h_src @ iv.U).float().mean().item())
