"""MOSS puts image tokens first. The text refiner uses the same attention function,
so only calls inside a main block count."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from ..capture import AttentionRecorder, Layout

MOSS_PIPELINE_SHA256 = "1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_moss_module(path: str | Path):
    path = Path(path)
    with path.open("rb") as f:
        source = f.read(1 << 20)
    digest = hashlib.sha256(source).hexdigest()
    if digest != MOSS_PIPELINE_SHA256:
        raise RuntimeError(
            f"{path} has sha256 {digest}, not the reviewed {MOSS_PIPELINE_SHA256}. "
            "Read the new file before trusting it, then update MOSS_PIPELINE_SHA256."
        )
    name = "ditdaam_moss_pipeline"
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        # Do not reopen the checkpoint or consult bytecode in its directory.
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)  # noqa: S102
    except BaseException:
        del sys.modules[name]
        raise
    return module


def moss_prompt_offsets(tokenizer, prompt: str, max_sequence_length: int = 4096) -> list:
    """Character span inside ``prompt`` of every token MOSS feeds its text encoder (the whole chat-formatted
    string, exactly as ``MOSSImagePipeline.encode_prompt`` builds it). Template tokens get ``None``."""
    def format_chat(content):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )

    # A prompt such as "user" also occurs in the role header. Locate the insertion point separately.
    marker = "__DITDAAM_CONTENT__"
    prefix, _, suffix = format_chat(marker).partition(marker)
    formatted = format_chat(prompt)
    content = prompt.strip()
    if formatted != prefix + content + suffix:
        raise RuntimeError("unexpected MOSS chat template around the prompt")
    start = len(prefix)
    end = start + len(content)
    lead = len(prompt) - len(prompt.lstrip())
    enc = tokenizer(formatted, truncation=True, max_length=max_sequence_length, return_offsets_mapping=True)
    out = []
    for s, e in enc.offset_mapping:
        if e <= start or s >= end:
            out.append(None)
        else:
            out.append((lead + max(s, start) - start, lead + min(e, end) - start))
    return out


class MossCapture:
    """Exclude negative prompts and skip-layer guidance passes."""

    def __init__(
        self,
        transformer,
        recorder: AttentionRecorder,
        cond_embeds: torch.Tensor | None = None,
        attn_chunk: int | None = None,
    ) -> None:
        if recorder.head_weighting != "mean":
            raise ValueError("MOSS-Image has no per-head output gate; use head_weighting='mean'")
        self.model = transformer
        self.rec = recorder
        self.cond = cond_embeds
        self.attn_chunk = attn_chunk
        self.mod = sys.modules[type(transformer).__module__]
        self._handles: list = []
        self._orig = None

    def _pre_forward(self, module, args, kwargs):
        names = ["hidden_states", "timestep", "encoder_hidden_states", "encoder_attention_mask"]
        bound = dict(zip(names, args))
        bound.update({k: v for k, v in kwargs.items() if k in names})
        hidden, text = bound["hidden_states"], bound["encoder_hidden_states"]
        if hidden.shape[0] != 1:
            raise ValueError("attention capture supports batch size 1")
        mask = bound.get("encoder_attention_mask")
        if mask is not None:
            text = text[:, mask[0].bool()]
        _, _, h, w = hidden.shape
        n_image, text_len = h * w, text.shape[1]
        skip = kwargs.get("skip_layers")
        is_cond = not skip and (
            self.cond is None
            or (text.shape == self.cond.shape and torch.equal(text, self.cond.to(text.device, text.dtype)))
        )
        self.rec.begin_call(is_cond, Layout(slice(0, n_image), n_image, text_len, (h, w), None))
        return args, kwargs

    def _post_forward(self, module, args, output):
        self.rec.end_call()

    def _layer_pre(self, index):
        def hook(module, args):
            self.rec.layer = index

        return hook

    def _layer_post(self, module, args, output):
        self.rec.layer = None

    def _attention(self, q, k, v, rope, heads):
        capture = self.rec.wants()
        chunked = bool(self.attn_chunk) and q.shape[1] > self.attn_chunk
        if not capture and not chunked:
            return self._orig(q, k, v, rope, heads)
        shape = (*q.shape[:2], heads, q.shape[-1] // heads)
        qr = self.mod._rotate(q.reshape(shape), rope).transpose(1, 2).to(v.dtype)
        kr = self.mod._rotate(k.reshape(shape), rope).transpose(1, 2).to(v.dtype)
        if chunked:
            # same math as upstream _attention, one query chunk at a time
            vv = v.reshape(shape).transpose(1, 2)
            c = self.attn_chunk
            att = torch.cat(
                [F.scaled_dot_product_attention(qr[:, :, i : i + c], kr, vv) for i in range(0, qr.shape[2], c)], dim=2
            )
            out = att.transpose(1, 2).flatten(2)
        else:
            out = self._orig(q, k, v, rope, heads)
        if capture:
            self.rec.record(qr[0], kr[0])
        return out

    def __enter__(self):
        self._orig = self.mod._attention
        self.mod._attention = self._attention
        m = self.model
        self._handles.append(m.register_forward_pre_hook(self._pre_forward, with_kwargs=True))
        self._handles.append(m.register_forward_hook(self._post_forward))
        for i, layer in enumerate(m.layers):
            self._handles.append(layer.register_forward_pre_hook(self._layer_pre(i)))
            self._handles.append(layer.register_forward_hook(self._layer_post))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.mod._attention = self._orig
        self.rec.end_call()
        return False
