"""Is X larger than Y? Hypothesis: any curve in the number representation is not used.

The spec asks the model to repeat the larger number. Swapping X only at its final digit
token cannot change that answer correctly, because the model would still copy X's first
digit from the base prompt. A yes/no answer needs only the comparison.
"""

from __future__ import annotations

import random

from manifold_das.splits import hole_and_tail_split

from .base import TaskSpec


def number_compare(per_value: int = 16, seed: int = 0) -> TaskSpec:
    """Train 10-34 and 50-59; test the hole 35-49 and the tail 60-99. The context is Y."""
    rng = random.Random(seed)
    values = range(10, 100)
    shots = "Is 81 larger than 23? Answer: Yes\nIs 17 larger than 64? Answer: No\n"
    prefix = lambda x, y: f"{shots}Is {x}"
    return TaskSpec("number_compare", hole_and_tail_split(values, (35, 49), 60),
                    tuple((x, y) for x in values for y in rng.sample([v for v in values if v != x], per_value)),
                    prompt=lambda x, y: f"{prefix(x, y)} larger than {y}? Answer:", prefix=prefix,
                    answer=lambda x, y: " Yes" if x > y else " No")
