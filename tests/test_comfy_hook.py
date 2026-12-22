"""ComfyUI hook logic against small stand-ins that follow ComfyUI's calling conventions. The real ComfyUI code
is exercised in tests/comfy/."""

import torch
from torch import nn

from ditdaam.comfy_hook import (
    ComfyCapture,
    cond_images,
    grid_for,
    resolve_layout,
    step_index,
)
from ditdaam.core import mean_text_attention
from ditdaam.live import LiveCapture

KEY = "optimized_attention_override"


def attention(q, k, v, heads, mask=None, skip_reshape=False, transformer_options=None, preferred=None, **kwargs):
    """What ComfyUI's wrap_attn does: an override in transformer_options replaces the kernel (and, as in
    0.45, also the block's preferred kernel)."""
    def kernel(q, k, v, heads, **kw):
        return ("default", q.shape)

    if transformer_options is not None and KEY in transformer_options:
        return transformer_options[KEY](kernel, q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                                        transformer_options=transformer_options, _inside_attn_wrapper=True, **kwargs)
    return (preferred or kernel)(q, k, v, heads, mask=mask, skip_reshape=skip_reshape,
                                 transformer_options=transformer_options, **kwargs)


class TextFirstDiT(nn.Module):
    """[text | image], publishes img_slice like ComfyUI's Flux-family models. q/k are fixed per block."""

    def __init__(self, heads=2, dim=4, blocks=2):
        super().__init__()
        self.heads, self.dim, self.n_blocks, self.patch = heads, dim, blocks, 2
        self.calls = []

    def qk(self, batch, length, block):
        g = torch.Generator().manual_seed(100 + block)
        return (torch.randn(batch, self.heads, length, self.dim, generator=g),
                torch.randn(batch, self.heads, length, self.dim, generator=g))

    def forward(self, x, timesteps, context, transformer_options=None, **kwargs):
        to = dict(transformer_options or {})
        n_text = context.shape[1]
        n_image = (x.shape[-2] // self.patch) * (x.shape[-1] // self.patch)
        attention(*self.qk(x.shape[0], n_text, 99), None, self.heads, skip_reshape=True, transformer_options=to)  # text refiner
        to["img_slice"] = [n_text, n_text + n_image]
        for i in range(self.n_blocks):
            to["block_index"] = i
            q, k = self.qk(x.shape[0], n_text + n_image, i)
            self.calls.append(attention(q, k, None, self.heads, skip_reshape=True, transformer_options=to))
        return x


class Executor:
    def __init__(self, model):
        self.class_obj = model

    def __call__(self, *args, **kwargs):
        return self.class_obj(*args, **kwargs)


def run(model, cap, to, batch=1, hw=(4, 4), n_text=3):
    x, context = torch.zeros(batch, 16, *hw), torch.zeros(batch, n_text, 8)
    return cap.diffusion_model(Executor(model), x, torch.ones(batch), context, to)


def options(step=0, cond_or_uncond=(0,)):
    sig = torch.tensor([1.0, 0.6, 0.3, 0.0])
    return {"cond_or_uncond": list(cond_or_uncond), "sigmas": sig[step : step + 1], "sample_sigmas": sig}


def test_grid_for_tries_patch_sizes():
    assert grid_for(64, 8, 8) == (8, 8) and grid_for(16, 8, 8) == (4, 4) and grid_for(6, 5, 3) == (3, 2)
    assert grid_for(7, 8, 8) is None


def test_step_index_is_the_nearest_schedule_entry():
    sig = torch.tensor([1.0, 0.6, 0.3, 0.0])
    assert step_index(torch.tensor([0.6]), sig) == 1 and step_index(torch.tensor([0.999]), sig) == 0
    assert step_index(None, sig) is None


def test_cond_images_picks_the_conditional_chunk():
    assert cond_images([0], 2) == [(0, 0), (1, 1)]
    assert cond_images([1, 0], 4) == [(2, 0), (3, 1)]
    assert cond_images([1], 1) == [] and cond_images(None, 1) == [(0, 0)]


def test_layout_from_img_slice_is_text_first_and_leaves_reference_tokens_out():
    to = {"img_slice": [3, 3 + 4 + 2], "reference_image_num_tokens": [2]}
    lay = resolve_layout("Anything", 9, 9, 3, (4, 4), to)
    assert (lay.image, lay.text_start, lay.text_len, lay.grid) == (slice(3, 7), 0, 3, (2, 2))
    assert resolve_layout("Anything", 9, 9, 5, (4, 4), to) is None  # text block is not the conditioning


def test_layout_image_first_only_for_listed_models():
    main = {"block_index": 0}
    lay = resolve_layout("MOSSImage", 16 + 3, 16 + 3 + 5, 3, (4, 4), main)  # cached reference keys appended
    assert (lay.image, lay.text_start, lay.text_len, lay.grid) == (slice(0, 16), 16, 3, (4, 4))
    assert resolve_layout("SomeNewModel", 19, 19, 3, (4, 4), main) is None
    # ComfyUI's reference-only pass runs the same blocks before the main loop sets block_index
    assert resolve_layout("MOSSImage", 32, 32, 3, (4, 4), {}) is None


def test_layout_cross_attention():
    lay = resolve_layout("UNet", 4, 3, 3, (4, 4), {})
    assert (lay.image, lay.text_start, lay.text_len, lay.grid) == (slice(0, 4), 0, 3, (2, 2))


def test_capture_matches_the_maths_and_leaves_options_clean():
    model, live = TextFirstDiT(), LiveCapture()
    cap, to = ComfyCapture(live), options()
    run(model, cap, to)
    assert KEY not in to
    rec = live.last()
    assert rec.count == 2 and rec.grid == (2, 2) and rec.text_len == 3 and rec.blocks == {0, 1}
    want = sum(mean_text_attention(q[0][:, 3:], k[0][:, :3]).T for q, k in (model.qk(1, 7, 0), model.qk(1, 7, 1))) / 2
    assert torch.allclose(rec.maps(), want, atol=1e-6)
    assert model.calls == [("default", torch.Size([1, 2, 7, 4]))] * 2  # the real kernel still ran


def test_only_the_conditional_half_of_a_cfg_batch_is_captured():
    model, live = TextFirstDiT(blocks=1), LiveCapture()
    run(model, ComfyCapture(live), options(cond_or_uncond=(1, 0)), batch=2)
    q, k = model.qk(2, 7, 0)
    assert len(live.records) == 1
    assert torch.allclose(live.last().maps(), mean_text_attention(q[1][:, 3:], k[1][:, :3]).T, atol=1e-6)


def test_uncond_only_call_is_left_alone():
    model, live = TextFirstDiT(), LiveCapture()
    run(model, ComfyCapture(live), options(cond_or_uncond=(1,)))
    assert live.records == [] and live.problems == []


def test_an_existing_override_still_runs_and_stays():
    seen = []

    def other(func, *args, **kwargs):
        seen.append(args[0].shape)
        return func(*args, **kwargs)

    model, live = TextFirstDiT(blocks=1), LiveCapture()
    to = options()
    to[KEY] = other
    run(model, ComfyCapture(live), to)
    assert to[KEY] is other and len(seen) == 2 and live.last().count == 1


def test_skipped_step_installs_nothing():
    model, live = TextFirstDiT(), LiveCapture(every=2)
    cap = ComfyCapture(live)
    watched = {}
    orig = model.forward
    model.forward = lambda x, t, c, to, **kw: (watched.update(has=KEY in to), orig(x, t, c, to, **kw))[1]
    run(model, cap, options(step=1))
    assert watched == {"has": False} and live.records == []
    run(model, cap, options(step=2))
    assert watched == {"has": True} and live.last().steps == {2}


def test_block_filter():
    model, live = TextFirstDiT(blocks=3), LiveCapture(blocks={2})
    run(model, ComfyCapture(live), options())
    assert live.last().blocks == {2} and live.last().count == 1


def test_capture_error_never_reaches_the_sampler():
    model, live = TextFirstDiT(), LiveCapture()
    live.observe = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    out = run(model, ComfyCapture(live), options())
    assert out.shape == (1, 16, 4, 4) and live.active is False and "boom" in live.problems[0]
    assert len(model.calls) == 2


def test_unknown_joint_model_is_named_once_and_draws_nothing():
    class Mystery(TextFirstDiT):
        def forward(self, x, timesteps, context, transformer_options=None, **kwargs):
            q, k = self.qk(1, 19, 0)
            attention(q, k, None, self.heads, skip_reshape=True, transformer_options=transformer_options)
            return x

    live = LiveCapture()
    cap = ComfyCapture(live)
    run(Mystery(), cap, options())
    run(Mystery(), cap, options(step=1))
    assert live.records == [] and len(live.problems) == 1 and "Mystery" in live.problems[0]


def test_flattened_queries_and_a_blocks_preferred_kernel():
    """ComfyUI 0.45: q/k arrive as [B, L, heads * dim] and a block may carry its own attention kernel, which
    ComfyUI skips while an override is set. Capture must put it back."""
    used = []

    class Holder:
        function = staticmethod(lambda q, k, v, heads, **kw: used.append("preferred") or "preferred-out")

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.comfy_attention = Holder()

        def forward(self, q, k, heads, to):
            return attention(q, k, None, heads, transformer_options=to, preferred=self.comfy_attention.function)

    class ImageFirst(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()

        def forward(self, x, timestep, context, transformer_options=None, **kwargs):
            g = torch.Generator().manual_seed(0)
            self.q, self.k = torch.randn(1, 19, 8, generator=g), torch.randn(1, 19, 8, generator=g)
            self.out = self.block(self.q, self.k, 2, {**(transformer_options or {}), "block_index": 0})
            return x

    ImageFirst.__name__ = "MOSSImage"
    model, live = ImageFirst(), LiveCapture()
    run(model, ComfyCapture(live), options())
    assert used == ["preferred"] and model.out == "preferred-out"
    q = model.q[0].unflatten(-1, (2, 4)).transpose(0, 1)
    k = model.k[0].unflatten(-1, (2, 4)).transpose(0, 1)
    assert torch.allclose(live.last().maps(), mean_text_attention(q[:, :16], k[:, 16:19]).T, atol=1e-6)


def test_outer_sample_starts_a_new_run():
    model, live = TextFirstDiT(blocks=1), LiveCapture()
    cap = ComfyCapture(live)
    for _ in range(2):
        cap.outer_sample(lambda: run(model, cap, options()))
    assert sorted(r.run for r in live.records) == [0, 1]


def test_latents_with_a_frame_axis_are_captured():
    """ComfyUI gives Krea 2 its latents as [B, C, 1, H, W] (Wan-style latent format)."""
    model, live = TextFirstDiT(blocks=1), LiveCapture()
    cap = ComfyCapture(live)
    x, context = torch.zeros(1, 16, 1, 4, 4), torch.zeros(1, 3, 8)
    cap.diffusion_model(Executor(model), x, torch.ones(1), context, options())
    assert live.last().grid == (2, 2) and live.last().count == 1


def test_multi_gpu_sampling_is_refused_with_a_note():
    model, live = TextFirstDiT(), LiveCapture()
    out = run(model, ComfyCapture(live), {**options(), "multigpu_thread_device": torch.device("cpu")})
    assert out.shape == (1, 16, 4, 4) and len(model.calls) == 2
    assert live.records == [] and "multi-GPU" in live.problems[0]


def test_a_hook_setup_error_never_reaches_the_sampler(monkeypatch):
    class Holder:
        function = None

    model, live = TextFirstDiT(), LiveCapture()
    model.attn = nn.Linear(1, 1)
    model.attn.comfy_attention = Holder()
    monkeypatch.setattr(nn.Module, "register_forward_pre_hook", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hooks")))
    out = run(model, ComfyCapture(live), options())
    assert out.shape == (1, 16, 4, 4) and len(model.calls) == 2 and "hooks" in live.problems[0]


def test_separate_positive_conditions_do_not_share_token_positions():
    live = LiveCapture()
    cap, model = ComfyCapture(live), TextFirstDiT()
    live.begin_run()
    for uid in ("dog", "cat"):
        run(model, cap, dict(options(), uuids=[uid]))
    assert live.last() is None
    assert "multiple positive" in live.problems[0].lower()


def test_multiple_positive_chunks_without_ids_are_rejected():
    live = LiveCapture()
    run(TextFirstDiT(), ComfyCapture(live), options(cond_or_uncond=(0, 0)), batch=2)
    assert live.last() is None and live.problems
