"""Is year Y1 before year Y2? Exploratory: straight, curved or helical time?

Of the spec's two wordings this is the comparison one, again as yes/no: "10 years after
YYYY is" needs a four-token answer, whose first tokens hardly depend on the year.
"""

from __future__ import annotations

import random

from manifold_das.splits import contiguous_split

from .base import TaskSpec


def _clear(a: int, b: int) -> bool:
    """Leave out years under 10 apart, where Qwen2.5-1.5B is least accurate."""
    return abs(a - b) >= 10


def year_offset(per_value: int = 12, seed: int = 0) -> TaskSpec:
    """Train 1900-1975, test 1976-2020. The context is the second year."""
    rng = random.Random(seed)
    years = range(1900, 2021)
    shots = ("Is the year 1912 before the year 1987? Answer: Yes\n"
             "Is the year 2003 before the year 1931? Answer: No\n")
    prefix = lambda a, b: f"{shots}Is the year {a}"
    return TaskSpec("year_offset", contiguous_split(years, 76),
                    tuple((a, b) for a in years for b in rng.sample([y for y in years if _clear(a, y)], per_value)),
                    prompt=lambda a, b: f"{prefix(a, b)} before the year {b}? Answer:", prefix=prefix,
                    answer=lambda a, b: " Yes" if a < b else " No", clear=_clear)
