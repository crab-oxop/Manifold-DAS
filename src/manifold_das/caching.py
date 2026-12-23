"""Run a frozen language model once up to layer l, then only layers l+1.. for every swap.

Prompts are padded on the right. In a causal model later tokens cannot affect earlier ones,
so the padding needs no attention mask as long as each prompt is read at its own last token.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def decoder_parts(model: nn.Module) -> tuple[nn.ModuleList, nn.Module]:
    """(blocks, final norm) of a GPT-2, Qwen2 or Gemma-2 style causal language model."""
    if hasattr(model, "transformer"):
        return model.transformer.h, model.transformer.ln_f
    return model.model.layers, model.model.norm


class LayerCache:
    """Residual stream after block `layer` (0-based) for a fixed set of prompts."""

    def __init__(self, hidden: torch.Tensor, last: torch.Tensor, model: nn.Module, layer: int,
                 calls: list[tuple[tuple, dict]]):
        self.hidden, self.last = hidden, last  # [U, T, d], [U]
        self.model, self.layer, self.calls = model, layer, calls

    def at(self, rows: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """[N], [N] -> activations [N, d], in float32."""
        return self.hidden[rows, positions].float()

    def run_from(self, rows: torch.Tensor, positions: torch.Tensor, h_new: torch.Tensor) -> torch.Tensor:
        """Put h_new [B, d] at (rows, positions), run the later blocks, return last-token logits [B, V]."""
        blocks, norm = decoder_parts(self.model)
        n = torch.arange(len(rows), device=self.hidden.device)
        h = self.hidden[rows].clone()
        h[n, positions] = h_new.to(h.dtype)
        for block, (args, kwargs) in zip(blocks[self.layer + 1:], self.calls[self.layer + 1:]):
            h = block(h, *args, **kwargs)
            h = h[0] if isinstance(h, tuple) else h
        logits = self.model.get_output_embeddings()(norm(h[n, self.last[rows]]))
        cap = getattr(self.model.config, "final_logit_softcapping", None)  # Gemma-2
        return logits if cap is None else cap * torch.tanh(logits / cap)


@torch.no_grad()
def cache_layers(model: nn.Module, ids: torch.Tensor, last: torch.Tensor, layers: list[int],
                 batch: int = 64) -> tuple[dict[int, LayerCache], torch.Tensor]:
    """One pass over the prompts ids [U, T]. Returns a cache per layer, and each top token [U]."""
    blocks, _ = decoder_parts(model)
    device = next(model.parameters()).device
    ids, last = ids.to(device), last.to(device)
    calls: list = [None] * len(blocks)
    kept: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    hooks = []

    def save_call(l):  # masks and position encodings; from a one-prompt batch, so they broadcast
        return lambda module, args, kwargs: calls.__setitem__(l, (args[1:], kwargs))

    def save_output(l):
        return lambda module, args, out: kept[l].append(out[0] if isinstance(out, tuple) else out)

    try:
        hooks = [b.register_forward_pre_hook(save_call(l), with_kwargs=True) for l, b in enumerate(blocks)]
        model(ids[:1], use_cache=False)
        for hook in hooks:
            hook.remove()
        hooks = [blocks[l].register_forward_hook(save_output(l)) for l in layers]
        top = []
        for rows in torch.arange(len(ids), device=device).split(batch):
            ends, column = last[rows].unique(return_inverse=True)
            logits = model(ids[rows], use_cache=False, logits_to_keep=ends).logits  # [b, len(ends), V]
            top.append(logits[torch.arange(len(rows), device=device), column].argmax(-1))
    finally:
        for hook in hooks:
            hook.remove()
    caches = {l: LayerCache(torch.cat(kept[l]), last, model, l, calls) for l in layers}
    return caches, torch.cat(top)
