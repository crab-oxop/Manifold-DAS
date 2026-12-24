"""Run a frozen language model once up to layer l, then only layers l+1.. for every swap.

Prompts are padded on the right. In a causal model later tokens cannot affect earlier ones,
so the padding needs no attention mask as long as each prompt is read at its own last token.
For the same reason a swap cannot affect anything before it. The opening tokens that all
prompts share (instructions, worked examples) are therefore run once and reused as cached
attention keys and values.
"""

from __future__ import annotations

import inspect

import torch
import torch.nn as nn
from transformers import Cache, DynamicCache


def decoder_parts(model: nn.Module) -> tuple[nn.ModuleList, nn.Module]:
    """(blocks, final norm) of a GPT-2, Qwen2 or Gemma-2 style causal language model."""
    if hasattr(model, "transformer"):
        return model.transformer.h, model.transformer.ln_f
    return model.model.layers, model.model.norm


def shared_prefix_length(ids: torch.Tensor, last: torch.Tensor) -> int:
    """Number of opening tokens identical in every prompt, leaving at least one token to run."""
    same = (ids == ids[0]).all(0)
    n = len(same) if same.all() else int((~same).nonzero()[0])
    return min(n, int(last.min()))


class FrozenModel:
    """A frozen model with its shared prefix already run."""

    @torch.no_grad()
    def __init__(self, model: nn.Module, ids: torch.Tensor, last: torch.Tensor):
        self.model = model
        self.blocks, self.norm = decoder_parts(model)
        self.prefix_len = shared_prefix_length(ids, last)
        # transformers renamed this argument in 2026; support both spellings.
        names = inspect.signature(model.forward).parameters
        self.cache_arg = "cache" if "cache" in names else "past_key_values"
        self.prefix = self._new_cache()
        if self.prefix_len:
            model(ids[:1, : self.prefix_len], **{self.cache_arg: self.prefix}, use_cache=True)
        # Record how the model calls each block (masks, position encodings), using one prompt
        # so that everything broadcasts over a batch.
        self.calls: list[tuple[tuple, dict]] = []
        hooks = [b.register_forward_pre_hook(lambda m, a, k: self.calls.append((a[1:], k)), with_kwargs=True)
                 for b in self.blocks]
        try:
            self.forward(ids[:1])
        finally:
            for hook in hooks:
                hook.remove()

    def _new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.model.config)

    def _expanded_prefix(self, batch: int, first_block: int) -> DynamicCache:
        """A fresh copy for each call, because running a block appends to it."""
        cache = self._new_cache()
        for i in range(first_block, len(self.blocks)):
            saved = self.prefix.layers[i]
            cache.update(saved.keys.expand(batch, -1, -1, -1), saved.values.expand(batch, -1, -1, -1), i)
        return cache

    def forward(self, ids: torch.Tensor, **kwargs):
        """Ordinary forward pass on full prompts [B, T], skipping the shared prefix."""
        if self.prefix_len:
            kwargs |= {self.cache_arg: self._expanded_prefix(len(ids), 0), "use_cache": True}
        else:
            kwargs["use_cache"] = False
        return self.model(ids[:, self.prefix_len:], **kwargs)

    def finish(self, h: torch.Tensor, layer: int, last: torch.Tensor) -> torch.Tensor:
        """Run the blocks after `layer` on h [B, T - prefix, d]; logits [B, V] at positions last [B]."""
        cache = self._expanded_prefix(len(h), layer + 1) if self.prefix_len else None
        fresh = lambda x: cache if isinstance(x, Cache) else x
        for block, (args, kwargs) in zip(self.blocks[layer + 1:], self.calls[layer + 1:]):
            h = block(h, *map(fresh, args), **{k: fresh(v) for k, v in kwargs.items()})
            h = h[0] if isinstance(h, tuple) else h
        h = h[torch.arange(len(h), device=h.device), last]
        logits = self.model.get_output_embeddings()(self.norm(h))
        cap = getattr(self.model.config, "final_logit_softcapping", None)  # Gemma-2
        return logits if cap is None else cap * torch.tanh(logits / cap)


class LayerCache:
    """Residual stream after block `layer` (0-based) for a fixed set of prompts. Positions are
    counted from the start of the full prompt."""

    def __init__(self, frozen: FrozenModel, layer: int, hidden: torch.Tensor, last: torch.Tensor):
        self.frozen, self.layer = frozen, layer
        self.hidden, self.last = hidden, last  # [U, T - prefix, d], [U]

    def _tail(self, positions: torch.Tensor) -> torch.Tensor:
        if (positions < self.frozen.prefix_len).any():
            raise ValueError("position lies inside the shared prefix, where all prompts are identical")
        return positions - self.frozen.prefix_len

    def at(self, rows: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """[N], [N] -> activations [N, d], in float32."""
        return self.hidden[rows, self._tail(positions)].float()

    def run_from(self, rows: torch.Tensor, positions: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        """Put h_new [B, d] at (rows, positions), run the later blocks, return last-token logits [B, V]."""
        h = self.hidden[rows].clone()
        h[torch.arange(len(rows), device=h.device), self._tail(positions)] = h_new.to(h.dtype)
        return self.frozen.finish(h, self.layer, self._tail(self.last[rows]))


@torch.no_grad()
def cache_layers(model: nn.Module, ids: torch.Tensor, last: torch.Tensor, layers: list[int],
                 batch: int = 64) -> tuple[dict[int, LayerCache], torch.Tensor]:
    """One pass over the prompts ids [U, T]. Returns a cache per layer, and each top token [U]."""
    device = next(model.parameters()).device
    ids, last = ids.to(device), last.to(device)
    frozen = FrozenModel(model, ids, last)
    kept: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    def save_output(l):
        return lambda module, args, out: kept[l].append(out[0] if isinstance(out, tuple) else out)

    hooks = [frozen.blocks[l].register_forward_hook(save_output(l)) for l in layers]
    top = []
    try:
        for rows in torch.arange(len(ids), device=device).split(batch):
            ends, column = (last[rows] - frozen.prefix_len).unique(return_inverse=True)
            logits = frozen.forward(ids[rows], logits_to_keep=ends).logits  # [b, len(ends), V]
            top.append(logits[torch.arange(len(rows), device=device), column].argmax(-1))
    finally:
        for hook in hooks:
            hook.remove()
    return {l: LayerCache(frozen, l, torch.cat(kept[l]), last) for l in layers}, torch.cat(top)
