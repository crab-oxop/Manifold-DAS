"""Cyclic arithmetic on months and clock hours. Hypothesis: the value lives on a circle."""

from __future__ import annotations

from itertools import product

from manifold_das.splits import contiguous_split

from .base import TaskSpec

MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")
NUMBERS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
# Small steps only: Qwen2.5-1.5B adds these reliably, but scores under 80% on larger ones.
OFFSETS = (-2, -1, 1, 2, 3)
EXAMPLES = ((2, 2), (9, -3), (5, 1), (0, -1), (11, 3), (7, -2))  # (value index, offset), shown as worked answers


def _cyclic_task(name: str, values: tuple[str, ...], question: str, unit: str) -> TaskSpec:
    """`question` has slots for the step ("2 months after") and the value."""
    def prefix(v: str, n: int) -> str:
        step = f"{abs(n)} {unit}{'s' if abs(n) > 1 else ''} {'after' if n > 0 else 'before'}"
        return question.format(step=step, value=v)

    after = lambda v, n: " " + values[(values.index(v) + n) % len(values)]
    ending = {"month": "?\nA:", "hour": " o'clock?\nA:"}[unit]
    shots = "".join(prefix(values[i], n) + ending + after(values[i], n) + "\n" for i, n in EXAMPLES)
    return TaskSpec(name, contiguous_split(values, 7), tuple(product(values, OFFSETS)),
                    prompt=lambda v, n: shots + prefix(v, n) + ending,
                    prefix=lambda v, n: shots + prefix(v, n), answer=after)


def months() -> TaskSpec:
    """Train January-July, test August-December. The context is the number of months added."""
    return _cyclic_task("cyclic_months", MONTHS, "Q: What month is {step} {value}", "month")


def clock() -> TaskSpec:
    """Train one-seven, test eight-twelve. Hours are words, so each answer is one token."""
    return _cyclic_task("cyclic_clock", NUMBERS, "Q: What time is {step} {value}", "hour")
