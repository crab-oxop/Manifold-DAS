"""What a language-model task is, and how it becomes tokens and interchange pairs."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import torch

from manifold_das.caching import LayerCache
from manifold_das.splits import ValueSplit
from manifold_das.trainer import InterchangeSet

Encode = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class TaskSpec:
    """A prompt holds one concept `value` (what we swap) and a `context` (everything else).

    After swapping in another value the right answer is answer(source value, base context).
    """

    name: str
    split: ValueSplit
    examples: tuple[tuple[Hashable, Hashable], ...]    # the (value, context) prompts to use
    prompt: Callable[[Hashable, Hashable], str]
    prefix: Callable[[Hashable, Hashable], str]        # the prompt, cut right after the value
    answer: Callable[[Hashable, Hashable], str]        # with its leading space, if any
    clear: Callable[[Hashable, Hashable], bool] = lambda value, context: True  # False: too close to call, not used


def intervention_position(encode: Encode, prompt: str, prefix: str) -> int:
    """Index of the last token of `prefix` within `prompt`."""
    full, head = list(encode(prompt)), list(encode(prefix))
    if not head or full[: len(head)] != head:
        raise ValueError(f"token boundary does not fall right after {prefix[-40:]!r}")
    return len(head) - 1


def answer_token(encode: Encode, prompt: str, answer: str) -> int:
    """First token of `answer` when it follows `prompt`."""
    head, full = list(encode(prompt)), list(encode(prompt + answer))
    if len(full) <= len(head) or full[: len(head)] != head:
        raise ValueError(f"{answer!r} does not start a new token after the prompt")
    return full[len(head)]


def value_token_count(encode: Encode, task: TaskSpec) -> int:
    """Check that every value takes the same number of tokens in the same context; return the
    number of tokens up to and including the value for the first context."""
    context = task.examples[0][1]
    seen: dict[int, Hashable] = {}
    for v in (*task.split.train, *task.split.test):
        seen.setdefault(intervention_position(encode, task.prompt(v, context), task.prefix(v, context)) + 1, v)
    if len(seen) != 1:
        raise ValueError(f"{task.name}: values disagree on token count: {seen}")
    return next(iter(seen))


@dataclass
class EncodedTask:
    task: TaskSpec
    encode: Encode
    ids: torch.Tensor      # [U, T] right-padded prompts
    last: torch.Tensor     # [U] index of each prompt's last token
    site: torch.Tensor     # [U] index of the value's last token
    answers: torch.Tensor  # [U] correct next token


def encode_task(task: TaskSpec, encode: Encode) -> EncodedTask:
    rows, site, answers = [], [], []
    for v, c in task.examples:
        prompt = task.prompt(v, c)
        rows.append(torch.tensor(list(encode(prompt))))
        site.append(intervention_position(encode, prompt, task.prefix(v, c)))
        answers.append(answer_token(encode, prompt, task.answer(v, c)))
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    return EncodedTask(task, encode, ids, torch.tensor([len(r) - 1 for r in rows]),
                       torch.tensor(site), torch.tensor(answers))


@dataclass
class PairRows:
    """Row numbers into EncodedTask, before choosing a layer."""

    base: torch.Tensor
    source: torch.Tensor
    y_base: torch.Tensor
    y_cf: torch.Tensor
    values: torch.Tensor

    def at_layer(self, enc: EncodedTask, cache: LayerCache) -> InterchangeSet:
        dev = cache.hidden.device
        base, source, site = self.base.to(dev), self.source.to(dev), enc.site.to(dev)
        return InterchangeSet(cache.at(base, site[base]), cache.at(source, site[source]),
                              self.y_base.to(dev), self.y_cf.to(dev), self.values.to(dev),
                              lambda h, i: cache.run_from(base[i], site[base[i]], h))


def sample_pairs(enc: EncodedTask, keep: torch.Tensor, n_train: int, n_eval: int, seed: int = 0) -> dict[str, PairRows]:
    """Sets "train", "in_dist", "ood_source", "ood_both" from the prompts where keep [U] is true.

    Up to half the pairs of each set leave the answer unchanged, so always changing the
    answer is not a winning strategy. "in_dist" pairs never appear in "train".
    """
    g = torch.Generator().manual_seed(seed)
    task = enc.task
    number = {v: i for i, v in enumerate((*task.split.train, *task.split.test))}
    vid = torch.tensor([number[v] for v, _ in task.examples])
    is_train = vid < len(task.split.train)
    pools = {"in_dist": (is_train, is_train), "ood_source": (is_train, ~is_train), "ood_both": (~is_train, ~is_train)}
    out = {}
    for kind, (base_ok, source_ok) in pools.items():
        base, source = ((ok & keep).nonzero()[:, 0] for ok in (base_ok, source_ok))
        n = n_eval + (n_train if kind == "in_dist" else 0)
        if not len(base) or not len(source):
            raise ValueError(f"{task.name}: no usable prompts for {kind}")
        draw = torch.stack([base[torch.randint(len(base), (12 * n,), generator=g)],
                            source[torch.randint(len(source), (12 * n,), generator=g)]], 1).unique(dim=0)
        draw = draw[vid[draw[:, 0]] != vid[draw[:, 1]]]
        draw = draw[torch.randperm(len(draw), generator=g)]
        changed, same = [], []
        for b, s in draw.tolist():
            if not task.clear(task.examples[s][0], task.examples[b][1]):
                continue
            y = task.answer(task.examples[s][0], task.examples[b][1])
            (changed if y != task.answer(*task.examples[b]) else same).append((b, s, y))
        half = min(len(same), n // 2)
        rows = changed[: n - half] + same[:half]
        rows = [rows[i] for i in torch.randperm(len(rows), generator=g).tolist()]
        b, s = (torch.tensor([r[k] for r in rows]) for k in (0, 1))
        y_cf = torch.tensor([answer_token(enc.encode, task.prompt(*task.examples[r[0]]), r[2]) for r in rows])
        pairs = PairRows(b, s, enc.answers[b], y_cf, torch.stack([vid[b], vid[s]], 1))
        if kind == "in_dist":
            cut = min(n_eval, len(rows) // 4)
            parts = (slice(None, cut), slice(cut, None))
            out["in_dist"], out["train"] = (PairRows(*(getattr(pairs, f)[p] for f in pairs.__dataclass_fields__))
                                            for p in parts)
        else:
            out[kind] = pairs
    return out
