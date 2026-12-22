import math
from pathlib import Path

import pytest
import torch

from ditdaam.capture import AttentionRecorder
from ditdaam.models.moss import MossCapture, load_moss_module

FIXTURE = Path(__file__).parent / "fixtures" / "pipeline_moss_image.py"
H, W, L = 3, 4, 5


@pytest.fixture(scope="module")
def mod():
    return load_moss_module(FIXTURE)


def tiny_model(mod):
    torch.manual_seed(0)
    return mod.MOSSImageTransformer(
        dim=64, ffn_dim=96, num_heads=4, num_layers=3, text_dim=24, freq_dim=32, latent_channels=8
    ).eval()


def inputs(text_len=L, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(1, 8, H, W, generator=g),
        torch.tensor([700.0]),
        torch.randn(1, text_len, 24, generator=g),
        torch.ones(1, text_len, dtype=torch.bool),
    )


def reference_probs(mod, model, args):
    store = {}
    hooks = []
    for i, layer in enumerate(model.layers):
        hooks.append(layer.q_norm.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(("q", i), o)))
        hooks.append(layer.k_norm.register_forward_hook(lambda m, a, o, i=i: store.__setitem__(("k", i), o)))
    with torch.no_grad():
        model(*args)
    for h in hooks:
        h.remove()
    rope = model.rope(H, W, args[2].shape[1], torch.device("cpu"))
    probs = {}
    for i in range(len(model.layers)):
        q = mod._rotate(store[("q", i)], rope).transpose(1, 2)  # [B, heads, S, D]
        k = mod._rotate(store[("k", i)], rope).transpose(1, 2)
        logits = q.double() @ k.double().transpose(-1, -2) / math.sqrt(q.shape[-1])
        probs[i] = logits.softmax(-1)[0]
    return probs


def test_fixture_is_the_reviewed_upstream_file():
    from ditdaam.models.moss import MOSS_PIPELINE_SHA256, sha256_file

    assert sha256_file(FIXTURE) == MOSS_PIPELINE_SHA256


def test_capture_leaves_output_unchanged_and_restores_module(mod):
    model = tiny_model(mod)
    args = inputs()
    with torch.no_grad():
        plain = model(*args).sample
    original = mod._attention
    rec = AttentionRecorder([0, 2])
    with MossCapture(model, rec), torch.no_grad():
        captured = model(*args).sample
    assert torch.equal(plain, captured)
    assert mod._attention is original
    assert not model._forward_pre_hooks and not model._forward_hooks
    assert all(not l._forward_pre_hooks and not l._forward_hooks for l in model.layers)


def test_maps_match_independent_reference(mod):
    model = tiny_model(mod)
    args = inputs()
    probs = reference_probs(mod, model, args)
    rec = AttentionRecorder([0, 2, 4])
    with MossCapture(model, rec), torch.no_grad():
        model(*args)
    assert rec.grid == (H, W)
    steps, layers, maps = rec.stacked()
    assert steps == [0] and layers == [0, 1, 2]
    n = H * W
    for i in layers:
        ref = probs[i][:, :n, [n + 0, n + 2, n + 4]].mean(0).T  # image first, then text
        torch.testing.assert_close(maps[0, i].double(), ref, rtol=2e-3, atol=2e-4)


def test_negative_and_skip_layer_calls_are_not_captured(mod):
    model = tiny_model(mod)
    cond = inputs(seed=1)
    neg = inputs(text_len=3, seed=2)
    rec = AttentionRecorder([0])
    with MossCapture(model, rec, cond_embeds=cond[2]), torch.no_grad():
        for _ in range(2):
            model(*cond)
            model(cond[0], cond[1], neg[2], neg[3], skip_layers=[1])
            model(*cond, skip_layers=[2])  # SLG positive-skip branch
    assert rec.step == 1
    assert sorted((s, l) for _, s, l in rec.maps) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]


def test_gate_weighting_is_rejected_for_moss(mod):
    model = tiny_model(mod)
    with pytest.raises(ValueError, match="gate"):
        MossCapture(model, AttentionRecorder([0], head_weighting="gate"))


def test_query_chunked_attention_matches_unchunked(mod):
    model = tiny_model(mod)
    args = inputs()
    with torch.no_grad():
        with MossCapture(model, AttentionRecorder([0])):
            full = model(*args).sample
        with MossCapture(model, AttentionRecorder([0]), attn_chunk=5):
            chunked = model(*args).sample
    torch.testing.assert_close(chunked, full, rtol=1e-5, atol=1e-6)


def test_moss_int8_streaming_capture(mod, tmp_path):
    from ditdaam.quant import Int8Linear, load_streaming
    from ditdaam.run import _quantize_moss

    ref = tiny_model(mod)
    ref.save_pretrained(tmp_path)
    model = load_streaming(type(ref), tmp_path, device="cpu", dtype=torch.bfloat16, quantize=_quantize_moss)
    assert isinstance(model.layers[0].proj["k"], Int8Linear)
    rec = AttentionRecorder([0, 2])
    with torch.no_grad(), MossCapture(model, rec):
        out = model(*inputs()).sample
    assert torch.isfinite(out).all() and rec.stacked()[2].shape == (1, 3, 2, H * W)
    with torch.no_grad():
        expected = ref(*inputs()).sample
    assert (out - expected).norm() / expected.norm() < 0.1
