"""Cyclic arithmetic on months and clock hours. Hypothesis: the value lives on a circle."""

from __future__ import annotations

from itertools import product

from manifold_das.splits import contiguous_split

from .base import TaskSpec

MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")
NUMBERS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
OFFSETS = range(2, 12)


def months() -> TaskSpec:
    """Train January-July, test August-December. The context is the number of months added."""
    # Two worked examples show the format; without them a base model rarely answers in one word.
    shots = "Two months after March is May. Four months after October is February. "
    prefix = lambda m, n: f"{shots}{NUMBERS[n - 1].capitalize()} months after {m}"
    return TaskSpec("cyclic_months", contiguous_split(MONTHS, 7), tuple(product(MONTHS, OFFSETS)),
                    prompt=lambda m, n: prefix(m, n) + " is", prefix=prefix,
                    answer=lambda m, n: " " + MONTHS[(MONTHS.index(m) + n) % 12])


def clock() -> TaskSpec:
    """Train one-seven, test eight-twelve. Hours are words, so each answer is one token."""
    shots = "Two hours after three o'clock is five o'clock. Four hours after ten o'clock is two o'clock. "
    prefix = lambda h, n: f"{shots}{NUMBERS[n - 1].capitalize()} hours after {h}"
    return TaskSpec("cyclic_clock", contiguous_split(NUMBERS, 7), tuple(product(NUMBERS, OFFSETS)),
                    prompt=lambda h, n: prefix(h, n) + " o'clock is", prefix=prefix,
                    answer=lambda h, n: " " + NUMBERS[(NUMBERS.index(h) + n) % 12])
