"""The ComfyUI hook inside ComfyUI's real sampler and real model code, tiny random weights, CPU."""

import comfyui_version
import pytest
import tiny
import torch

from ditdaam.comfy_hook import patch_model
from ditdaam.live import LiveCapture

HAS_MOSS = tuple(int(x) for x in comfyui_version.__version__.split(".")[:2]) >= (0, 45)


def text(n, dim, seed):
    return torch.randn(1, n, dim, generator=torch.Generator().manual_seed(seed))


def unwrap(t):
    return t.peek() if hasattr(t, "peek") else t  # ComfyUI >= 0.45 passes q, k, v in containers


def record_attention(monkeypatch, module, name):
    """Record (q, k) of every attention call at the model's own call site (not through the override)."""
    calls = []
    original = getattr(module, name)

    def spy(q, k, v, heads, *args, **kwargs):
        calls.append((unwrap(q).detach().clone(), unwrap(k).detach().clone(), heads, kwargs.get("skip_reshape", False)))
        return original(q, k, v, heads, *args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


def naive(q, k):
    """[heads, n_image, dim], [heads, n_text, dim] -> [n_text, n_image], written out independently."""
    logits = q.double() @ k.double().transpose(-1, -2) / q.shape[-1] ** 0.5
    return logits.softmax(-1).mean(0).T.float()


KREA_LATENT = (1, 16, 1, 8, 8)  # ComfyUI's Krea 2 latent format has a frame axis


def test_krea2_capture_leaves_the_picture_unchanged():
    model, live = tiny.krea2(), LiveCapture()
    pos, neg = text(5, 96, 1), text(4, 96, 2)
    plain = tiny.sample(model, KREA_LATENT, pos, neg)
    captured = tiny.sample(patch_model(model, live), KREA_LATENT, pos, neg)
    assert torch.equal(plain, captured) and bool(torch.isfinite(plain).all())
    assert live.problems == [] and len(live.records) == 1
    rec = live.last()
    assert (rec.grid, rec.text_len, rec.count, rec.steps, rec.blocks) == ((4, 4), 5, 9, {0, 1, 2}, {0, 1, 2})
    assert torch.allclose(rec.maps().sum(0), torch.ones(16), atol=1e-5)  # each image token's attention sums to 1


def test_krea2_maps_match_a_reference_from_the_models_own_q_and_k(monkeypatch):
    import comfy.ldm.krea2.model as km

    calls = record_attention(monkeypatch, km, "optimized_attention_masked")
    model, live = tiny.krea2(), LiveCapture()
    tiny.sample(patch_model(model, live), KREA_LATENT, text(5, 96, 1), text(4, 96, 2))
    # sequence = [text 5 | image 16]; the unconditional calls have 4 text tokens, the text refiner has no image
    cond = [(q[0], k[0]) for q, k, heads, skip in calls if q.shape[2] == 21]
    assert len(cond) == 9
    want = sum(naive(q[:, 5:21], k[:, :5]) for q, k in cond) / 9
    assert torch.allclose(live.last().maps(), want, atol=1e-5)


def test_krea2_batched_cfg_captures_the_prompt_half(monkeypatch):
    """Equal text lengths make ComfyUI run prompt and negative prompt as one batch of 2."""
    import comfy.ldm.krea2.model as km
    import comfy.patcher_extension as pe

    calls = record_attention(monkeypatch, km, "optimized_attention_masked")
    model, live = tiny.krea2(), LiveCapture()
    pos, neg = text(5, 96, 1), text(5, 96, 2)
    patched = patch_model(model, live)
    where = []
    patched.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "spy", lambda ex, *a, **k: (
        where.append([i for i in range(a[2].shape[0]) if torch.equal(a[2][i], pos[0].to(a[2]))]), ex(*a, **k))[1])
    tiny.sample(patched, KREA_LATENT, pos, neg)
    assert all(len(w) == 1 for w in where) and len(where) == 3  # one batched call per step
    joint = [(q, k) for q, k, heads, skip in calls if q.shape[2] == 21]
    assert len(joint) == 9 and joint[0][0].shape[0] == 2
    want = sum(naive(q[where[i // 3][0]][:, 5:21], k[where[i // 3][0]][:, :5]) for i, (q, k) in enumerate(joint)) / 9
    assert len(live.records) == 1 and torch.allclose(live.last().maps(), want, atol=1e-5)


def test_krea2_filters():
    model, live = tiny.krea2(), LiveCapture(blocks={1}, every=2)
    tiny.sample(patch_model(model, live), KREA_LATENT, text(5, 96, 1), text(4, 96, 2))
    assert (live.last().steps, live.last().blocks, live.last().count) == ({0, 2}, {1}, 2)


def test_two_sampling_runs_give_two_records():
    model, live = tiny.krea2(), LiveCapture()
    patched = patch_model(model, live)
    tiny.sample(patched, KREA_LATENT, text(5, 96, 1), text(4, 96, 2))
    tiny.sample(patched, (1, 16, 1, 8, 12), text(5, 96, 1), text(4, 96, 2))
    assert [r.grid for r in live.records] == [(4, 4), (4, 6)] and live.last(run=-2).grid == (4, 4)


moss_only = pytest.mark.skipif(not HAS_MOSS, reason="MOSS-Image arrived in ComfyUI 0.45")
MOSS_LATENT = (1, 128, 4, 4)


@moss_only
def test_moss_capture_leaves_the_picture_unchanged():
    model, live = tiny.moss(), LiveCapture()
    pos, neg = text(5, 32, 1), text(4, 32, 2)
    plain = tiny.sample(model, MOSS_LATENT, pos, neg)
    captured = tiny.sample(patch_model(model, live), MOSS_LATENT, pos, neg)
    assert torch.equal(plain, captured) and bool(torch.isfinite(plain).all())
    assert live.problems == [] and len(live.records) == 1
    rec = live.last()
    assert (rec.grid, rec.text_len, rec.count, rec.steps, rec.blocks) == ((4, 4), 5, 9, {0, 1, 2}, {0, 1, 2})


@moss_only
def test_moss_maps_match_a_reference_from_the_models_own_q_and_k(monkeypatch):
    import comfy.ldm.moss_image.model as mm

    calls = record_attention(monkeypatch, mm, "optimized_attention")
    model, live = tiny.moss(), LiveCapture()
    tiny.sample(patch_model(model, live), MOSS_LATENT, text(5, 32, 1), text(4, 32, 2))
    # sequence = [image 16 | text 5], q and k arrive flattened as [B, L, heads * dim]
    cond = [(q[0].unflatten(-1, (heads, -1)).transpose(0, 1), k[0].unflatten(-1, (heads, -1)).transpose(0, 1))
            for q, k, heads, skip in calls if q.shape[1] == 21]
    assert len(cond) == 9
    want = sum(naive(q[:, :16], k[:, 16:21]) for q, k in cond) / 9
    assert torch.allclose(live.last().maps(), want, atol=1e-5)


def test_multiple_positive_prompts_keep_sampling_without_mixing_maps():
    import comfy.sample

    live = LiveCapture()
    model = patch_model(tiny.krea2(), live)
    noise = torch.randn(KREA_LATENT)
    pos = [[text(5, 96, seed), {}] for seed in (1, 2)]
    neg = [[text(4, 96, 3), {}]]
    out = comfy.sample.sample(model, noise, 3, 2.0, "euler", "simple", pos, neg,
                              torch.zeros_like(noise), seed=0, disable_pbar=True)
    assert torch.isfinite(out).all() and live.last() is None
    assert "multiple positive" in live.problems[0].lower()
    tiny.sample(model, KREA_LATENT, pos[0][0], neg[0][0])
    assert live.last().count == 9 and not live.problems
