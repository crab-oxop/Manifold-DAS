"""Train one chart on interchange pairs and score it on held-out values."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .charts.base import InvertibleChart
from .intervention import ManifoldDASIntervention
from .losses import manifold_das_loss, off_target_kl
from .metrics import EvalReport


@dataclass
class InterchangeSet:
    """Cached activations at the intervention site, plus how to finish the forward pass."""

    h_base: torch.Tensor                                        # [N, d]
    h_src: torch.Tensor                                         # [N, d]
    y_base: torch.Tensor                                        # [N] what the task says without a swap
    y_cf: torch.Tensor                                          # [N] what it says after the swap
    values: torch.Tensor                                        # [N, 2] ids of the (base, source) concept values
    run: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]   # (h_new [B, d], row index [B]) -> logits

    def __len__(self) -> int:
        return len(self.y_cf)

    def subset(self, idx: torch.Tensor) -> "InterchangeSet":
        return InterchangeSet(self.h_base[idx], self.h_src[idx], self.y_base[idx], self.y_cf[idx],
                              self.values[idx], lambda h, i: self.run(h, idx[i]))


@dataclass
class TrainConfig:
    lr: float = 3e-3
    epochs: int = 30
    batch_size: int = 64
    patience: int = 6            # epochs without a better validation loss
    val_fraction: float = 0.15   # cut from the training data, never from test values
    val_by: str = "value"        # "value": validate on training values the fit never sees; "row": on unseen rows
    random_restarts: int = 2     # on top of one start from PCA
    lambda_curv: float = 1e-3
    lambda_kl: float = 0.0


@torch.no_grad()
def swapped_logits(iv: ManifoldDASIntervention, data: InterchangeSet) -> torch.Tensor:
    """[N, V] logits after the swap. For small data only; `score` streams."""
    return data.run(iv(data.h_base, data.h_src), torch.arange(len(data)))


@torch.no_grad()
def score(iv: ManifoldDASIntervention, data: InterchangeSet, batch: int = 256) -> tuple[float, float]:
    """(IIA, mean cross-entropy), in batches so a 150k-token vocabulary fits in memory."""
    hits, loss = 0.0, 0.0
    for i in torch.arange(len(data)).split(batch):
        logits, y = data.run(iv(data.h_base[i], data.h_src[i]), i).float(), data.y_cf[i]
        hits += (logits.argmax(-1) == y).sum().item()
        loss += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
    return hits / len(data), loss / len(data)


def train_val_split(train: InterchangeSet, cfg: TrainConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Row indices (fit, validation), using torch's global random state.

    By value, some training values are set aside: fitting rows contain none of them, and
    validation rows have one as their source. This copies the real test (unseen source
    values), so it prefers starts that learned the geometry over starts that memorized.
    """
    if cfg.val_by == "row":
        order = torch.randperm(len(train))
        n_val = max(1, int(cfg.val_fraction * len(train)))
        return order[n_val:], order[:n_val]
    if cfg.val_by != "value":
        raise ValueError(f"val_by must be 'value' or 'row', got {cfg.val_by!r}")
    ids = train.values.unique()
    held_out = ids[torch.randperm(len(ids))[: max(1, round(cfg.val_fraction * len(ids)))]]
    is_held = torch.isin(train.values, held_out)  # [N, 2]
    return (~is_held.any(1)).nonzero()[:, 0], (is_held[:, 1] & ~is_held[:, 0]).nonzero()[:, 0]


def _fit_once(iv: ManifoldDASIntervention, train: InterchangeSet, val: InterchangeSet,
              cfg: TrainConfig) -> float:
    """Train in place, keep the best-validation weights, and return that validation loss."""
    opt = torch.optim.AdamW(iv.parameters(), lr=cfg.lr, weight_decay=0.0)
    steps = cfg.epochs * -(-len(train) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state, stale = score(iv, val)[1], copy.deepcopy(iv.state_dict()), 0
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
        now = score(iv, val)[1]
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
    fit_rows, val_rows = train_val_split(train, cfg)
    fit, val = train.subset(fit_rows), train.subset(val_rows)
    h = torch.cat([fit.h_base, fit.h_src])
    runs = []
    for start in range(1 + cfg.random_restarts):
        iv = ManifoldDASIntervention(h.shape[1], make_chart()).to(h.device)
        if start == 0:
            iv.init_from_pca(h)
        else:
            iv.chart.fit((h.float() @ iv.U).detach())
        runs.append((_fit_once(iv, fit, val, cfg), start, iv))
    return min(runs)[2]


@torch.no_grad()
def evaluate(iv: ManifoldDASIntervention, in_dist: InterchangeSet, ood_source: InterchangeSet,
             ood_both: InterchangeSet, *, chart_name: str, model_name: str, task_name: str,
             layer: int = 0, seed: int = 0) -> EvalReport:
    kl = 0.0
    for i in torch.arange(len(ood_source)).split(256):
        h_base = ood_source.h_base[i]
        targets = torch.stack([ood_source.y_base[i], ood_source.y_cf[i]], 1)
        kl += len(i) * off_target_kl(ood_source.run(h_base, i),
                                     ood_source.run(iv(h_base, ood_source.h_src[i]), i), targets).item()
    chart = iv.chart
    return EvalReport(
        model_name=model_name, task_name=task_name, layer=layer, chart_name=chart_name,
        ambient_dim=chart.ambient_dim, causal_dims=chart.causal_dims, lipschitz_L=chart.lipschitz_bound,
        seed=seed, in_dist_iia=score(iv, in_dist)[0],
        ood_iia=score(iv, ood_source)[0], ood_both_iia=score(iv, ood_both)[0],
        off_target_kl=kl / len(ood_source),
        ood_in_box_fraction=chart.in_box(ood_source.h_src.float() @ iv.U).float().mean().item())
