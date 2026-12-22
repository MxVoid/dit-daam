import math

import pytest
import torch
from diffusers import Krea2Pipeline, Krea2Transformer2DModel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers import transformer_krea2 as tk

from ditdaam.capture import AttentionRecorder
from ditdaam.models.krea2 import Krea2Capture, compact_text

GH, GW, T = 3, 4, 5


def tiny_model():
    torch.manual_seed(0)
    m = Krea2Transformer2DModel(
        in_channels=16,
        num_layers=3,
        attention_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        timestep_embed_dim=32,
        text_hidden_dim=32,
        num_text_layers=3,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=48,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(4, 6, 6),
    ).eval()
    # give the zero-initialised tables some signal so every path matters
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    return m


def inputs(text_len=T, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {
        "hidden_states": torch.randn(1, GH * GW, 16, generator=g),
        "encoder_hidden_states": torch.randn(1, text_len, 3, 32, generator=g),
        "timestep": torch.tensor([0.6]),
        "position_ids": Krea2Pipeline.prepare_position_ids(text_len, GH, GW, torch.device("cpu")),
        "return_dict": False,
    }


def reference_probs(model, inp):
    """Independent path: grab normed q/k, rotate with diffusers' own RoPE, full softmax."""
    store = {}
    hooks = []
    for i, block in enumerate(model.transformer_blocks):
        hooks.append(block.attn.norm_q.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(("q", i), o)))
        hooks.append(block.attn.norm_k.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(("k", i), o)))
        hooks.append(block.attn.to_gate.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(("g", i), o)))
    with torch.no_grad():
        out = model(**inp)[0]
    for h in hooks:
        h.remove()
    rope = model.rotary_emb(inp["position_ids"])
    probs = {}
    for i, block in enumerate(model.transformer_blocks):
        q = apply_rotary_emb(store[("q", i)], rope, sequence_dim=1)
        k = apply_rotary_emb(store[("k", i)], rope, sequence_dim=1)
        k = k.repeat_interleave(block.attn.num_heads // block.attn.num_kv_heads, dim=2)
        logits = torch.einsum("bshd,bthd->bhst", q.double(), k.double()) / math.sqrt(q.shape[-1])
        probs[i] = logits.softmax(-1)[0]  # [H, S, S]
    return out, probs, store


def test_capture_leaves_output_unchanged_and_restores_everything():
    model = tiny_model()
    inp = inputs()
    with torch.no_grad():
        plain = model(**inp)[0]
    original_dispatch = tk.dispatch_attention_fn
    rec = AttentionRecorder([0, 2, 4])
    with Krea2Capture(model, rec), torch.no_grad():
        captured = model(**inp)[0]
    assert torch.equal(plain, captured)
    assert tk.dispatch_attention_fn is original_dispatch
    assert not model._forward_pre_hooks and not model._forward_hooks
    assert all(not b._forward_pre_hooks and not b._forward_hooks for b in model.transformer_blocks)


def test_maps_match_independent_reference():
    model = tiny_model()
    inp = inputs()
    _, probs, _ = reference_probs(model, inp)
    rec = AttentionRecorder([0, 2, 4])
    with Krea2Capture(model, rec), torch.no_grad():
        model(**inp)
    assert rec.grid == (GH, GW)
    steps, layers, maps = rec.stacked()
    assert steps == [0] and layers == [0, 1, 2]
    for i in layers:
        ref = probs[i][:, T:, [0, 2, 4]].mean(0).T  # [tokens, image]
        torch.testing.assert_close(maps[0, i].double(), ref, rtol=2e-3, atol=2e-4)


def test_gate_weighting_uses_mean_sigmoid_gate_per_head():
    model = tiny_model()
    inp = inputs()
    _, probs, store = reference_probs(model, inp)
    rec = AttentionRecorder([1, 3], head_weighting="gate")
    with Krea2Capture(model, rec), torch.no_grad():
        model(**inp)
    _, _, maps = rec.stacked()
    for i in range(3):
        gate = torch.sigmoid(store[("g", i)][0, T:].double()).unflatten(-1, (4, 16)).mean(-1).T  # [H, N]
        p = probs[i][:, T:, [1, 3]]
        ref = ((p * gate[..., None]).sum(0) / gate.sum(0)[..., None]).T
        torch.testing.assert_close(maps[0, i].double(), ref, rtol=2e-3, atol=2e-4)


def test_dropping_padding_is_equivalent_to_masked_padding():
    model = tiny_model()
    valid = torch.tensor([1, 1, 1, 0, 0, 0, 1, 1], dtype=torch.bool)  # [prompt | PAD | suffix]
    padded = inputs(text_len=8)
    padded["encoder_attention_mask"] = valid[None]
    compact_embeds, kept = compact_text(padded["encoder_hidden_states"], valid[None])
    assert kept.tolist() == [0, 1, 2, 6, 7]
    compact = dict(padded, encoder_hidden_states=compact_embeds, encoder_attention_mask=None)
    compact["position_ids"] = Krea2Pipeline.prepare_position_ids(5, GH, GW, torch.device("cpu"))
    rec_pad, rec_cmp = AttentionRecorder([0, 1, 2]), AttentionRecorder([0, 1, 2])
    with torch.no_grad():
        with Krea2Capture(model, rec_pad, drop_full_mask=False):
            out_pad = model(**padded)[0]
        with Krea2Capture(model, rec_cmp):
            out_cmp = model(**compact)[0]
    torch.testing.assert_close(out_pad, out_cmp, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(rec_pad.stacked()[2], rec_cmp.stacked()[2], rtol=1e-3, atol=1e-5)


def test_all_true_mask_is_dropped_without_changing_output():
    model = tiny_model()
    inp = inputs()
    with torch.no_grad():
        ref = model(**inp)[0]
    seen = {}
    orig = tk.dispatch_attention_fn
    with Krea2Capture(model, AttentionRecorder([0])), torch.no_grad():
        wrapped = tk.dispatch_attention_fn

        def spy(*a, **kw):
            seen.setdefault("masks", []).append(kw.get("attn_mask"))
            return wrapped(*a, **kw)

        tk.dispatch_attention_fn = spy
        out = model(**dict(inp, encoder_attention_mask=torch.ones(1, T, dtype=torch.bool)))[0]
        tk.dispatch_attention_fn = wrapped
    assert tk.dispatch_attention_fn is orig
    torch.testing.assert_close(out, ref)
    assert all(m is None for m in seen["masks"])


def test_only_conditional_calls_are_captured_and_steps_counted():
    model = tiny_model()
    cond = inputs(seed=1)
    uncond = inputs(text_len=3, seed=2)
    uncond["hidden_states"] = cond["hidden_states"]
    rec = AttentionRecorder([0], layers={1}, steps={0, 2})
    with Krea2Capture(model, rec, cond_embeds=cond["encoder_hidden_states"]), torch.no_grad():
        for _ in range(3):
            model(**cond)
            model(**uncond)
    assert rec.step == 2
    assert sorted((s, l) for _, s, l in rec.maps) == [(0, 1), (2, 1)]


def test_batch_larger_than_one_is_rejected():
    model = tiny_model()
    inp = inputs()
    inp["hidden_states"] = inp["hidden_states"].repeat(2, 1, 1)
    inp["encoder_hidden_states"] = inp["encoder_hidden_states"].repeat(2, 1, 1, 1)
    with Krea2Capture(model, AttentionRecorder([0])), torch.no_grad(), pytest.raises(ValueError, match="batch"):
        model(**inp)


def test_query_chunked_attention_matches_unchunked():
    model = tiny_model()
    inp = inputs()
    rec_a, rec_b = AttentionRecorder([0, 1]), AttentionRecorder([0, 1])
    with torch.no_grad():
        with Krea2Capture(model, rec_a):
            full = model(**inp)[0]
        with Krea2Capture(model, rec_b, attn_chunk=4):  # 17 tokens -> 5 query chunks
            chunked = model(**inp)[0]
    torch.testing.assert_close(chunked, full, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(rec_b.stacked()[2], rec_a.stacked()[2])
