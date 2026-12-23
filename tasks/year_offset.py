"""Did year Y1 come before year Y2? Exploratory: straight, curved or helical time?

Of the spec's two wordings this is the comparison one, again as yes/no: "10 years after
YYYY is" needs a four-token answer, whose first tokens hardly depend on the year.
"""

from __future__ import annotations

import random

from manifold_das.splits import contiguous_split

from .base import TaskSpec


def year_offset(per_value: int = 12, seed: int = 0) -> TaskSpec:
    """Train 1900-1975, test 1976-2020. The context is the second year."""
    rng = random.Random(seed)
    years = range(1900, 2021)
    shots = "Did 1912 come before 1987? Answer: Yes\nDid 2003 come before 1931? Answer: No\n"
    prefix = lambda a, b: f"{shots}Did {a}"
    return TaskSpec("year_offset", contiguous_split(years, 76),
                    tuple((a, b) for a in years for b in rng.sample([y for y in years if y != a], per_value)),
                    prompt=lambda a, b: f"{prefix(a, b)} come before {b}? Answer:", prefix=prefix,
                    answer=lambda a, b: " Yes" if a < b else " No")
