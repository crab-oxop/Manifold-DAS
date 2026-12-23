"""Training loss: counterfactual cross-entropy + curvature penalty + optional off-target KL."""

import torch
import torch.nn.functional as F

from .charts.base import InvertibleChart


def off_target_kl(base_logits: torch.Tensor, int_logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Mean KL(p_base || p_int) over the vocabulary with the target tokens removed.

    base_logits, int_logits: [B, V]. target_ids: [B, T], the tokens allowed to change
    (base answer and counterfactual answer). Both distributions are renormalized. A row
    whose whole vocabulary is a target has nothing left to distort and counts as 0.
    """
    keep = torch.ones_like(base_logits, dtype=torch.bool).scatter(1, target_ids, False)
    has_rest = keep.any(1)
    base_logits, int_logits, keep = base_logits[has_rest], int_logits[has_rest], keep[has_rest]
    log_p = F.log_softmax(base_logits.float().masked_fill(~keep, -torch.inf), -1)
    log_q = F.log_softmax(int_logits.float().masked_fill(~keep, -torch.inf), -1)
    diff = torch.where(keep, log_p, 0.0) - torch.where(keep, log_q, 0.0)
    return (log_p.exp() * diff).sum() / len(has_rest)


def manifold_das_loss(int_logits: torch.Tensor, y_cf: torch.Tensor, chart: InvertibleChart,
                      base_logits: torch.Tensor | None = None, y_base: torch.Tensor | None = None,
                      lambda_curv: float = 1e-3, lambda_kl: float = 0.0) -> torch.Tensor:
    """int_logits [B, V] are the intervened logits at the answer position; y_cf, y_base are [B]."""
    loss = F.cross_entropy(int_logits.float(), y_cf)
    loss = loss + lambda_curv * chart.curvature_penalty().to(loss.device)
    if lambda_kl:
        if base_logits is None or y_base is None:
            raise ValueError("lambda_kl > 0 needs base_logits and y_base")
        loss = loss + lambda_kl * off_target_kl(base_logits, int_logits, torch.stack([y_base, y_cf], 1))
    return loss
