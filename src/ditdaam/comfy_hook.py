"""Chain the existing attention override and restore it after each model call.
Unknown layouts must be skipped because guessing can assign attention to the wrong words."""

from __future__ import annotations

import logging
import math
import weakref
from dataclasses import dataclass, field

import torch

from .align import context_offsets, piece_offsets, token_pieces
from .capture import Layout
from .live import LiveCapture, text_bias

OVERRIDE = "optimized_attention_override"
IMAGE_FIRST = {"MOSSImage"}  # joint sequence [image | text | refs], no img_slice published


def grid_for(n_image: int, height: int, width: int) -> tuple[int, int] | None:
    """Token grid of an ``height x width`` latent holding ``n_image`` tokens (patch 1, 2, 4 or 8)."""
    for patch in (1, 2, 4, 8):
        gh, gw = math.ceil(height / patch), math.ceil(width / patch)
        if gh * gw == n_image:
            return gh, gw
    return None


def resolve_layout(
    model_name: str,
    q_len: int,
    k_len: int,
    n_text: int,
    hw: tuple[int, int],
    transformer_options: dict,
    patch: int | None = None,
) -> Layout | None:
    """Where image queries and text keys sit in one attention call, or ``None`` when this call is not an
    image->text attention this adapter understands."""
    height, width = hw
    if k_len == n_text and q_len != k_len:  # cross-attention
        grid = grid_for(q_len, height, width)
        return Layout(slice(0, q_len), 0, n_text, grid) if grid else None
    img_slice = transformer_options.get("img_slice")
    if img_slice is not None:
        start, end = int(img_slice[0]), int(img_slice[1])
        n_image = end - start - sum(transformer_options.get("reference_image_num_tokens") or [])
        grid = grid_for(n_image, height, width)
        if start != n_text or grid is None or q_len < end or k_len < end:
            return None
        return Layout(slice(start, start + n_image), 0, n_text, grid)
    if model_name in IMAGE_FIRST and "block_index" in transformer_options:  # not the reference-only pass
        p = patch or 1
        grid = (math.ceil(height / p), math.ceil(width / p))
        n_image = grid[0] * grid[1]
        if q_len < n_image + n_text or k_len < q_len:
            return None
        return Layout(slice(0, n_image), n_image, n_text, grid)
    return None


def cond_images(cond_or_uncond, batch: int) -> list[tuple[int, int]]:
    """``(batch index, image index)`` of the conditional entries. ComfyUI stacks one chunk per entry of
    ``cond_or_uncond`` (0 = conditional, 1 = unconditional)."""
    flags = list(cond_or_uncond) if cond_or_uncond is not None else [0]
    chunk = max(1, batch // max(1, len(flags)))
    return [(c * chunk + i, i) for c, flag in enumerate(flags) if flag == 0 for i in range(chunk) if c * chunk + i < batch]


def step_index(sigmas, sample_sigmas) -> int | None:
    """Which entry of the run's sigma schedule the current call is closest to."""
    if sigmas is None or sample_sigmas is None:
        return None
    sigma = sigmas.flatten()[0].float().cpu()
    return int((sample_sigmas.float().cpu() - sigma).abs().argmin())


def find_transformer_options(args, kwargs) -> dict | None:
    """The transformer_options dict of a diffusion-model call (its position differs between models)."""
    to = kwargs.get("transformer_options")
    if isinstance(to, dict):
        return to
    for a in args:
        if isinstance(a, dict) and ("cond_or_uncond" in a or "sigmas" in a or "sample_sigmas" in a):
            return a
    for a in args:
        if isinstance(a, dict):
            return a
    return None


@dataclass
class _Call:
    model_name: str
    patch: int | None
    hw: tuple[int, int]
    n_text: int
    flags: list | None
    step: int
    prev: object = None
    counter: int = 0
    matched: int = 0
    preferred: list = field(default_factory=list)


class ComfyCapture:
    def __init__(self, live: LiveCapture) -> None:
        self.live = live
        self._call: _Call | None = None
        self._steps = 0
        self._positive_id = None
        self._watched: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def outer_sample(self, executor, *args, **kwargs):
        self.live.begin_run()
        self._steps = 0
        self._positive_id = None
        try:
            return executor(*args, **kwargs)
        finally:
            self.live.end_run()

    def diffusion_model(self, executor, *args, **kwargs):
        live = self.live
        to = find_transformer_options(args, kwargs)
        call, hooks = None, []
        if live.active and to is not None:
            try:
                call = self._prepare(executor, args, to)
                if call is not None:
                    hooks = self._watch_preferred(getattr(executor, "class_obj", None), call)
            except Exception as exc:  # noqa: BLE001 - capture must never break sampling
                live.fail(exc)
                call = None
        if call is None:
            return executor(*args, **kwargs)
        had, call.prev = OVERRIDE in to, to.get(OVERRIDE)
        self._call = call
        to[OVERRIDE] = self._override
        try:
            return executor(*args, **kwargs)
        finally:
            if had:
                to[OVERRIDE] = call.prev
            else:
                to.pop(OVERRIDE, None)
            for h in hooks:
                h.remove()
            self._call = None
            if call.matched == 0 and live.active:
                live.note(
                    f"{call.model_name}: no attention call matched a known layout, so there is no heatmap. "
                    f"Known: models that publish img_slice (text first), {sorted(IMAGE_FIRST)} (image first), "
                    "cross-attention."
                )

    def _prepare(self, executor, args, to) -> _Call | None:
        if len(args) < 3 or not torch.is_tensor(args[0]) or not torch.is_tensor(args[2]):
            return None
        if "multigpu_thread_device" in to:
            self.live.note("multi-GPU sampling is not supported yet, so there is no heatmap")
            return None
        x, context = args[0], args[2]
        if x.ndim not in (4, 5) or context.ndim != 3:  # 5: [B, C, frames, H, W], e.g. Krea 2's latent format
            return None
        flags = to.get("cond_or_uncond")
        positive = [i for i, flag in enumerate(flags if flags is not None else [0]) if flag == 0]
        if not positive:
            return None
        # ComfyUI can split positive conditions across calls, even at the same step.
        ids = to.get("uuids")
        uid = ids[positive[0]] if ids else None
        if len(positive) > 1 or (self._positive_id is not None and uid != self._positive_id):
            raise ValueError("multiple positive conditions cannot be labeled with a single prompt")
        self._positive_id = uid
        step = step_index(to.get("sigmas"), to.get("sample_sigmas"))
        if step is None:
            step, self._steps = self._steps, self._steps + 1
        if not self.live.wants(step, None):
            return None
        model = getattr(executor, "class_obj", None)
        patch = getattr(model, "patch_size", getattr(model, "patch", None))
        return _Call(type(model).__name__, patch if isinstance(patch, int) else None, tuple(x.shape[-2:]),
                     context.shape[1], flags, step)

    def _watch_preferred(self, model, call: _Call) -> list:
        """ComfyUI >= 0.45: a block may name its own attention kernel (``comfy_attention.function``), which
        ComfyUI skips while an override is set. Track which block is running so the override can use it."""
        if not isinstance(model, torch.nn.Module):
            return []
        mods = self._watched.get(model)
        if mods is None:
            mods = [m for m in model.modules() if hasattr(m, "comfy_attention")]
            self._watched[model] = mods
        def enter(mod, args):  # hooks must return None: a value would replace the block's input or output
            call.preferred.append(getattr(mod.comfy_attention, "function", None))

        def leave(mod, args, output):
            if call.preferred:
                call.preferred.pop()

        hooks = []
        try:
            for m in mods:
                hooks.append(m.register_forward_pre_hook(enter))
                hooks.append(m.register_forward_hook(leave, always_call=True))
        except BaseException:
            for h in hooks:
                h.remove()
            raise
        return hooks

    def _override(self, func, *args, **kwargs):
        call = self._call
        if call is not None and self.live.active:
            try:
                self._observe(call, args, kwargs)
            except Exception as exc:  # noqa: BLE001
                self.live.fail(exc)
        if call is not None and call.prev is not None:
            return call.prev(func, *args, **kwargs)
        preferred = call.preferred[-1] if call is not None and call.preferred else None
        return (preferred or func)(*args, **kwargs)

    def _observe(self, call: _Call, args, kwargs) -> None:
        q, k = args[0], args[1]
        heads = args[3] if len(args) > 3 else kwargs["heads"]
        mask = args[4] if len(args) > 4 else kwargs.get("mask")
        to = kwargs.get("transformer_options") or {}
        if kwargs.get("skip_reshape", False):
            q4, k4 = q, k  # [B, heads, L, D]
        else:
            dim = q.shape[-1] // heads
            q4 = q.unflatten(-1, (heads, dim)).transpose(1, 2)
            k4 = k.unflatten(-1, (k.shape[-1] // dim, dim)).transpose(1, 2)
        q_len, k_len = q4.shape[2], k4.shape[2]
        layout = resolve_layout(call.model_name, q_len, k_len, call.n_text, call.hw, to, call.patch)
        if layout is None:
            return
        block = to.get("block_index", call.counter)
        call.counter += 1
        call.matched += 1
        if not self.live.wants(call.step, block):
            return
        for batch_index, image in cond_images(call.flags, q4.shape[0]):
            self.live.observe(
                q4[batch_index], k4[batch_index], layout, step=call.step, block=block, image=image,
                scale=kwargs.get("scale"), bias=text_bias(mask, batch_index, layout, q_len, k_len),
            )


def patch_model(model, live: LiveCapture):
    import comfy.patcher_extension as pe

    patched = model.clone()
    capture = ComfyCapture(live)
    patched.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, "ditdaam", capture.outer_sample)
    patched.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "ditdaam", capture.diffusion_model)
    return patched


def prompt_offsets(tokenized: dict, tokenizer, prompt: str, n_text: int, empty: dict | None = None) -> list | None:
    """Prefer the encoder whose token count matches the captured text block."""
    best = None
    for name, batches in tokenized.items():
        inner = getattr(tokenizer, f"clip_{name}", None) or getattr(tokenizer, name, None)
        hf = getattr(inner, "tokenizer", None)
        if hf is None:
            continue
        ids = [entry[0] for batch in batches for entry in batch]

        def decode(seq, hf=hf):
            return hf.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        try:
            template = None
            if empty is not None and name in empty:
                template = "".join(token_pieces(decode, [entry[0] for batch in empty[name] for entry in batch]))
            offsets = piece_offsets(token_pieces(decode, ids), prompt, template)
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).debug("Skipping incompatible tokenizer %s", name)
            continue
        if offsets is None:
            continue
        fit = (len(ids) < n_text, abs(len(ids) - n_text))
        if best is None or fit < best[0]:
            best = (fit, context_offsets(offsets, n_text))
    return best[1] if best else None
