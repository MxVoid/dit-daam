"""Each provider(module, args, kwargs) gives the token layout for a model class.
Register it in PROVIDERS only when the image and text positions are known."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .capture import Layout
from .live import LiveCapture, text_bias


class UnsupportedModel(ValueError):
    pass


@dataclass
class Call:
    layout: Layout
    min_len: int  # attention calls with at least this many queries are the main blocks
    text: torch.Tensor | None = None  # the text embeddings given, to tell the prompt from the negative prompt


def _first(args, kwargs, index: int, name: str):
    return kwargs[name] if name in kwargs else (args[index] if len(args) > index else None)


def aitk_krea2(module, args, kwargs) -> Call | None:
    """ai-toolkit ``SingleStreamDiT.forward(img, context, t, pos, mask, reflen, ...)``: ``[text | image | refs]``,
    then padded to a multiple of 256 (the padding is masked)."""
    img, context, pos = _first(args, kwargs, 0, "img"), _first(args, kwargs, 1, "context"), _first(args, kwargs, 3, "pos")
    reflen = _first(args, kwargs, 5, "reflen") or 0
    if img is None or context is None or pos is None:
        return None
    n_text, n_image = context.shape[1], img.shape[1] - reflen
    where = pos[0, n_text : n_text + n_image]
    grid = (int(where[:, 1].max()) + 1, int(where[:, 2].max()) + 1)
    if grid[0] * grid[1] != n_image:
        return None
    return Call(Layout(slice(n_text, n_text + n_image), 0, n_text, grid), n_text + n_image, context)


def aitk_moss(module, args, kwargs) -> Call | None:
    """ai-toolkit ``MossImageTransformer.forward(hidden_states, timestep, encoder_hidden_states,
    encoder_attention_mask, skip_layers, ref_latents, ...)``: ``[image | text | refs]``. Skip-layer calls
    (guidance branch) and reference-image calls are not captured."""
    hidden, text = _first(args, kwargs, 0, "hidden_states"), _first(args, kwargs, 2, "encoder_hidden_states")
    mask = _first(args, kwargs, 3, "encoder_attention_mask")
    if hidden is None or text is None or _first(args, kwargs, 4, "skip_layers") or _first(args, kwargs, 5, "ref_latents"):
        return None
    if mask is not None:
        text = text[:, : int(mask.bool().sum(1).max())] if bool(mask[:, : int(mask.bool().sum(1).max())].all()) else None
        if text is None:
            return None
    height, width = hidden.shape[-2:]
    n_image, n_text = height * width, text.shape[1]
    return Call(Layout(slice(0, n_image), n_image, n_text, (height, width)), n_image + n_text, text)


PROVIDERS: dict[str, Callable] = {
    "SingleStreamDiT": aitk_krea2,
    "MossImageTransformer": aitk_moss,
}


def provider_for(model) -> Callable | None:
    for cls in type(model).__mro__:
        if cls.__name__ in PROVIDERS:
            return PROVIDERS[cls.__name__]
    return None


def _same_text(a: torch.Tensor, b) -> bool:
    if isinstance(b, (list, tuple)):
        b = b[0]
    if a is None or b is None or a.shape[0] != 1:
        return False
    a2 = a[0].reshape(a.shape[1], -1)
    b2 = b.reshape(-1, a2.shape[1]) if b.numel() == a2.numel() else None
    return b2 is not None and torch.equal(a2, b2.to(a2.device, a2.dtype))


class TorchCapture:
    """The SDPA hook is process-wide. Count matching conditional forwards as sampling steps."""

    def __init__(self, model, live: LiveCapture, cond_text=None, provider: Callable | None = None) -> None:
        self.model, self.live, self.cond_text = model, live, cond_text
        self.provider = provider or provider_for(model)
        if self.provider is None:
            raise UnsupportedModel(
                f"{type(model).__name__}: no layout provider, so no heatmap. Known: {sorted(PROVIDERS)}. "
                "See ditdaam/sdpa_hook.py for how to add one."
            )
        self._active: Call | None = None
        self._step = 0
        self._now = 0
        self._block = 0
        self._handles: list = []
        self._orig = None

    def _pre(self, module, args, kwargs):
        self._active = None
        if not self.live.active:
            return
        try:
            call = self.provider(module, args, kwargs)
            if call is None or (self.cond_text is not None and not _same_text(call.text, self.cond_text)):
                return
            self._now, self._step = self._step, self._step + 1
            if self.live.wants(self._now, None):
                self._active, self._block = call, 0
        except Exception as exc:  # noqa: BLE001 - capture must never break the model
            self.live.fail(exc)

    def _post(self, module, args, output):
        self._active = None

    def _sdpa(self, *args, **kwargs):
        call = self._active
        if call is not None and self.live.active:
            try:
                self._observe(call, args, kwargs)
            except Exception as exc:  # noqa: BLE001
                self.live.fail(exc)
        return self._orig(*args, **kwargs)

    def _observe(self, call: Call, args, kwargs) -> None:
        q, k = _first(args, kwargs, 0, "query"), _first(args, kwargs, 1, "key")
        if q is None or k is None or q.ndim != 4 or q.shape[2] < call.min_len or k.shape[2] < call.min_len:
            return
        block, self._block = self._block, self._block + 1
        if not self.live.wants(self._now, block):
            return
        mask = _first(args, kwargs, 3, "attn_mask")
        for b in range(q.shape[0]):
            self.live.observe(
                q[b], k[b], call.layout, step=self._now, block=block, image=b, scale=kwargs.get("scale"),
                bias=text_bias(mask, b, call.layout, q.shape[2], k.shape[2]),
            )

    def __enter__(self):
        self._handles.append(self.model.register_forward_pre_hook(self._pre, with_kwargs=True))
        self._handles.append(self.model.register_forward_hook(self._post, always_call=True))
        self._orig = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = self._sdpa
        return self

    def __exit__(self, *exc):
        F.scaled_dot_product_attention = self._orig
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._active = None
        return False
