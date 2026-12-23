"""Task description, counterfactual pairs, and the token-alignment check."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

from manifold_das.splits import ValueSplit


@dataclass(frozen=True)
class CounterfactualPair:
    base_prompt: str
    source_prompt: str
    base_value: Hashable
    source_value: Hashable
    base_answer: str
    counterfactual_answer: str  # correct answer once the base run holds source_value


@dataclass(frozen=True)
class TaskSpec:
    name: str
    split: ValueSplit
    prompt: Callable[[Hashable], str]  # concept value -> full prompt
    prefix: Callable[[Hashable], str]  # the same prompt, cut right after the concept value


def intervention_position(encode: Callable[[str], Sequence[int]], prompt: str, prefix: str) -> int:
    """Index of the last token of `prefix` within `prompt`."""
    full, head = list(encode(prompt)), list(encode(prefix))
    if not head or full[: len(head)] != head:
        raise ValueError(f"token boundary does not fall right after {prefix!r}")
    return len(head) - 1


def assert_aligned(encode: Callable[[str], Sequence[int]], task: TaskSpec) -> int:
    """Check every value gives the same token count and position; return that position."""
    seen: dict[tuple[int, int], Hashable] = {}
    for v in (*task.split.train, *task.split.test):
        prompt = task.prompt(v)
        seen.setdefault((len(encode(prompt)), intervention_position(encode, prompt, task.prefix(v))), v)
    if len(seen) != 1:
        raise ValueError(f"{task.name}: values disagree on (length, position): {seen}")
    return next(iter(seen))[1]
