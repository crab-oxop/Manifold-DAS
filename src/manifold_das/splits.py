"""Value-level splits: test on concept VALUES never seen in training, not on new prompts."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class ValueSplit:
    train: tuple[Hashable, ...]
    test: tuple[Hashable, ...]

    def __post_init__(self):
        if not self.train or not self.test:
            raise ValueError("train and test must both be non-empty")
        if len(set(self.train)) != len(self.train) or len(set(self.test)) != len(self.test):
            raise ValueError("duplicate values in a split")
        overlap = set(self.train) & set(self.test)
        if overlap:
            raise ValueError(f"values in both train and test: {sorted(overlap, key=str)}")

    def pairs(self, kind: str) -> list[tuple[Hashable, Hashable]]:
        """All (base, source) value pairs with base != source.

        "in_dist": both in train.  "ood_source": base in train, source in test.
        "ood_both": both in test.
        """
        groups = {"in_dist": (self.train, self.train), "ood_source": (self.train, self.test),
                  "ood_both": (self.test, self.test)}
        if kind not in groups:
            raise ValueError(f"kind must be one of {list(groups)}, got {kind!r}")
        return [(b, s) for b, s in product(*groups[kind]) if b != s]


def contiguous_split(values: Sequence[Hashable], n_train: int) -> ValueSplit:
    """Hold out one contiguous arc: the first n_train values train, the rest test."""
    return ValueSplit(tuple(values[:n_train]), tuple(values[n_train:]))


def hole_and_tail_split(values: Sequence[int], hole: tuple[int, int], tail_start: int) -> ValueSplit:
    """Hold out an interior hole (inclusive range) and every value >= tail_start."""
    lo, hi = hole
    if not min(values) < lo <= hi < tail_start - 1:
        raise ValueError("the hole must have training values on both sides, before the tail")
    held_out = [v for v in values if lo <= v <= hi or v >= tail_start]
    return ValueSplit(tuple(v for v in values if v not in set(held_out)), tuple(held_out))
