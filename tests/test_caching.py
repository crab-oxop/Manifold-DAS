import pytest
import pyvene as pv
import torch
from transformers import (Gemma2Config, Gemma2ForCausalLM, GPT2Config, GPT2LMHeadModel, Qwen2Config,
                          Qwen2ForCausalLM)

from manifold_das import CircleTorusChart, ManifoldDASIntervention, contiguous_split
from manifold_das.caching import cache_layers
from tasks.base import TaskSpec, encode_task, sample_pairs

SMALL = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32)
MODELS = {
    "gpt2": lambda: GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=4, n_head=4)),
    "qwen2": lambda: Qwen2ForCausalLM(Qwen2Config(**SMALL)),
    # A tight soft cap, so that forgetting it would change the logits.
    "gemma2": lambda: Gemma2ForCausalLM(Gemma2Config(**SMALL, head_dim=8, final_logit_softcapping=0.5)),
}


def build(name):
    torch.manual_seed(0)
    return MODELS[name]().eval().requires_grad_(False)


def random_prompts(n=12, T=10, shared=0):
    g = torch.Generator().manual_seed(1)
    ids, last = torch.randint(1, 64, (n, T), generator=g), torch.randint(4, T, (n,), generator=g)
    for i, end in enumerate(last):
        ids[i, end + 1:] = 0  # right padding
    ids[:, :shared] = ids[0, :shared]
    return ids, last


@pytest.mark.parametrize("layer", [0, 2, 3])
@pytest.mark.parametrize("shared", [0, 3])
@pytest.mark.parametrize("name", MODELS)
def test_partial_forward_equals_full_forward(name, shared, layer):
    model, (ids, last) = build(name), random_prompts(shared=shared)
    caches, top = cache_layers(model, ids, last, [layer], batch=5)
    assert caches[layer].frozen.prefix_len == shared
    rows, pos = torch.arange(len(ids)), torch.full((len(ids),), 3)
    for _ in range(2):  # a second call must not see keys left over from the first
        out = caches[layer].run_from(rows, pos, caches[layer].at(rows, pos))
    unpadded = torch.stack([model(ids[i:i + 1, : last[i] + 1]).logits[0, -1] for i in rows])
    torch.testing.assert_close(out, unpadded, atol=1e-5, rtol=1e-5)
    assert (top == unpadded.argmax(-1)).all()


@pytest.mark.parametrize("shared", [0, 2])
@pytest.mark.parametrize("name", MODELS)
def test_cached_swap_equals_pyvene(name, shared):
    """The fast path must agree with an ordinary pyvene interchange intervention."""
    model, layer, pos = build(name), 1, 3
    ids = torch.randint(1, 64, (6, 8), generator=torch.Generator().manual_seed(2))
    ids[:, :shared] = ids[0, :shared]
    base, source = ids[:3], ids[3:]
    iv = ManifoldDASIntervention(32, CircleTorusChart(2))
    caches, _ = cache_layers(model, ids, torch.full((6,), 7), [layer])
    at = torch.full((3,), pos)
    h_new = iv(caches[layer].at(torch.arange(3), at), caches[layer].at(torch.arange(3, 6), at))
    fast = caches[layer].run_from(torch.arange(3), at, h_new)
    hooked = []

    def swap(module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        hooked.append(h[:, pos])
        if len(hooked) == 2:  # second call is the base run: insert the swap
            h = h.clone()
            h[:, pos] = iv(h[:, pos], hooked[0])
            return (h, *out[1:]) if isinstance(out, tuple) else h

    if name == "gpt2":
        pv_model = pv.IntervenableModel(pv.IntervenableConfig(
            [{"layer": layer, "component": "block_output", "intervention": iv}]), model)
        slow = pv_model({"input_ids": base}, [{"input_ids": source}], {"sources->base": pos})[1].logits[:, -1]
    else:  # pyvene looks modules up by model class; a plain hook is an equally independent check
        handle = model.model.layers[layer].register_forward_hook(swap)
        model(source)
        slow = model(base).logits[:, -1]
        handle.remove()
    torch.testing.assert_close(fast, slow, atol=1e-5, rtol=1e-5)


def test_positions_in_the_shared_prefix_are_rejected():
    model, (ids, last) = build("gpt2"), random_prompts(shared=3)
    cache = cache_layers(model, ids, last, [1])[0][1]
    with pytest.raises(ValueError, match="shared prefix"):
        cache.at(torch.arange(2), torch.tensor([2, 2]))


def test_gradients_reach_the_intervention_only():
    model, (ids, last) = build("qwen2"), random_prompts(shared=2)
    caches, _ = cache_layers(model, ids, last, [1])
    iv = ManifoldDASIntervention(32, CircleTorusChart(1))
    rows, pos = torch.arange(6), torch.full((6,), 2)
    h = caches[1].at(rows, pos)
    caches[1].run_from(rows, pos, iv(h, h.flip(0))).logsumexp(-1).sum().backward()
    assert iv.proj.parametrizations.weight.original.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def test_sampled_pairs():
    encode = lambda text: [ord(c) for c in text]
    values = range(10)
    task = TaskSpec("toy", contiguous_split(values, 6), tuple((v, c) for v in values for c in range(8)),
                    prompt=lambda v, c: f"{v}+{c}=", prefix=lambda v, c: f"{v}",
                    answer=lambda v, c: "y" if v + c > 8 else "n")
    enc = encode_task(task, encode)
    keep = torch.ones(80, dtype=torch.bool)
    keep[::7] = False
    sets = sample_pairs(enc, keep, n_train=300, n_eval=100)
    pairs = {k: set(zip(p.base.tolist(), p.source.tolist())) for k, p in sets.items()}
    assert pairs["train"].isdisjoint(pairs["in_dist"])
    for kind, p in sets.items():
        assert keep[p.base].all() and keep[p.source].all()
        assert 0.4 < (p.y_base != p.y_cf).float().mean() < 0.65
        for b, s, y0, y1, vb, vs in zip(p.base.tolist(), p.source.tolist(), p.y_base, p.y_cf, *p.values.T.tolist()):
            (v_b, ctx), (v_s, _) = task.examples[b], task.examples[s]
            assert (v_b, v_s) == (vb, vs) and v_b != v_s
            assert (y0, y1) == (ord(task.answer(v_b, ctx)), ord(task.answer(v_s, ctx)))
            assert (v_b < 6, v_s < 6) == {"ood_source": (True, False), "ood_both": (False, False)}.get(kind, (True, True))
