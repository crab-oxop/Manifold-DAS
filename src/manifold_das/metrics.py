"""Interchange intervention accuracy (IIA), capacity comparisons, and the report format."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import torch


def iia(logits: torch.Tensor, y_cf: torch.Tensor) -> float:
    """Fraction of examples whose top prediction is the counterfactual answer."""
    return (logits.argmax(-1) == y_cf).float().mean().item()


def geometry_lift(chart_ood: float, linear1d_ood: float) -> float:
    """OOD-IIA gained by bending the coordinate, compared with one straight direction."""
    return chart_ood - linear1d_ood


def one_dof_ratio(chart_ood: float, linear_md_ood: float) -> float:
    """Near 1: one curved coordinate does as well as swapping the whole flat subspace."""
    return chart_ood / linear_md_ood if linear_md_ood > 0 else float("nan")


@dataclass
class EvalReport:
    model_name: str
    task_name: str
    layer: int
    chart_name: str
    ambient_dim: int
    causal_dims: int
    lipschitz_L: float
    seed: int
    in_dist_iia: float      # base and source values both seen in training, unseen pairs
    ood_iia: float          # base seen, source value never seen (primary metric)
    ood_both_iia: float     # neither value seen
    off_target_kl: float
    ood_in_box_fraction: float

    def to_json(self) -> str:
        """One JSON line. An uncapped L is written as the string "inf", which plain JSON lacks."""
        row = asdict(self)
        if row["lipschitz_L"] == float("inf"):
            row["lipschitz_L"] = "inf"
        return json.dumps(row)
