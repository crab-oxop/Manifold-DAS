"""Does the next word still fit on this line? Hypothesis: the character count is a curved arc.

The value is the number of characters already on the current line. The context is the text,
its line width W and the next word. The spec fixes W at 40 or 50, but then every count in
the training range leaves room for the next word and nothing is learned; here W is 20-56.
"""

from __future__ import annotations

import random

from manifold_das.splits import ValueSplit

from .base import TaskSpec

WORDS = ("the river ran past an old stone mill where children often played in summer and my uncle would "
         "sit under a willow tree reading letters from distant friends while small boats carried apples "
         "bread and wool toward the busy market town beyond green hills").split()


def wrap(words: list[str], width: int) -> list[list[str]]:
    lines: list[list[str]] = [[]]
    for w in words:
        if lines[-1] and len(" ".join(lines[-1])) + 1 + len(w) > width:
            lines.append([])
        lines[-1].append(w)
    return lines


def linebreaking(per_value: int = 24, seed: int = 0) -> TaskSpec:
    """Train on counts 5-14 and 21-28; test the hole 15-20 and the tail 29-45."""
    rng = random.Random(seed)
    examples, wanted = [], {(c, brk): per_value // 2 for c in range(5, 46) for brk in (False, True)}
    while wanted:
        text = [rng.choice(WORDS) for _ in range(40)]
        width = rng.randint(20, 56)
        lines = wrap(text, width)
        spots = []  # every word boundary after three full lines, which show the pattern
        for i in range(3, len(lines)):
            for j in range(1, len(lines[i]) + 1):
                rest = lines[i][j:] or (lines[i + 1] if i + 1 < len(lines) else [])
                spots.append((len(" ".join(lines[i][:j])), i, j, rest[0] if rest else None))
        rng.shuffle(spots)
        for count, i, j, nxt in spots:
            key = (count, nxt is not None and count + 1 + len(nxt) > width)
            if nxt is None or key not in wanted or not _clear(count, ("", width, nxt)):
                continue
            wrapped = "\n".join([*(" ".join(line) for line in lines[:i]), " ".join(lines[i][:j])])
            prompt = f"Text: {' '.join(text)}\n\nWrapped at {width} columns:\n{wrapped}"
            examples.append((count, (prompt, width, nxt)))
            wanted[key] -= 1
            wanted = {k: n for k, n in wanted.items() if n and _possible(*k)}
            break  # one example per text
        wanted = {k: n for k, n in wanted.items() if _possible(*k)}
    counts = range(5, 46)
    test = tuple(c for c in counts if 15 <= c <= 20 or c >= 29)
    # A context pins its own prompt, so (value, context) pairs other than these have an answer but no text.
    return TaskSpec("linebreaking", ValueSplit(tuple(c for c in counts if c not in test), test), tuple(examples),
                    prompt=lambda c, ctx: ctx[0], prefix=lambda c, ctx: ctx[0],
                    answer=lambda c, ctx: "\n" if c + 1 + len(ctx[2]) > ctx[1] else " " + ctx[2], clear=_clear)


def _clear(count: int, context: tuple[str, int, str]) -> bool:
    """Leave out words that fit or miss by 3 characters or fewer: Qwen2.5-1.5B gets
    far fewer of those right than of the rest."""
    _, width, following = context
    return abs(width - count - 1 - len(following)) > 3


def _possible(count: int, must_break: bool) -> bool:
    """With W >= 20 and words of at most 8 letters, a line shorter than 15 never clearly breaks."""
    longest = max(map(len, WORDS))
    return not must_break or count + 1 + longest > 23
