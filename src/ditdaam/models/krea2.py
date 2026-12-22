"""Krea 2 dispatches attention through a module global. Hooks identify the active main block."""

from __future__ import annotations

import torch
from diffusers.models.transformers import transformer_krea2 as tk

from ..capture import AttentionRecorder, Layout

# Text template of Krea2Pipeline.get_text_hidden_states (diffusers 0.43). The runner asserts these still
# match the installed pipeline before use.
KREA2_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
KREA2_START_IDX = 34  # tokens of KREA2_PREFIX dropped from the encoder output
KREA2_SUFFIX_TOKENS = 5  # "<|im_end|>\n<|im_start|>assistant\n", appended after the padding


def krea2_prompt_offsets(tokenizer, prompt: str, max_sequence_length: int = 512) -> list:
    """Character span inside ``prompt`` of every token in Krea 2's text block (before padding is
    dropped): ``[prompt tokens | PAD | 5 suffix tokens]``. Template and padding tokens get ``None``."""
    enc = tokenizer(
        KREA2_PREFIX + prompt,
        truncation=True,
        max_length=max_sequence_length + KREA2_START_IDX - KREA2_SUFFIX_TOKENS,
        return_offsets_mapping=True,
    )
    n_prefix = len(tokenizer(KREA2_PREFIX).input_ids)
    if n_prefix != KREA2_START_IDX:
        raise RuntimeError(f"Krea 2 prefix tokenises to {n_prefix} tokens, expected {KREA2_START_IDX}")
    base = len(KREA2_PREFIX)
    prompt_offsets = [(s - base, e - base) for s, e in enc.offset_mapping[KREA2_START_IDX:]]
    n_pad = max_sequence_length - KREA2_SUFFIX_TOKENS - len(prompt_offsets)
    return prompt_offsets + [None] * (n_pad + KREA2_SUFFIX_TOKENS)


def compact_text(embeds: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop padded text tokens (batch 1). Krea 2 excludes them as keys everywhere and gives text tokens
    no positional phase in the main blocks, so the valid-only sequence gives the same result without
    an attention mask (which keeps SDPA on its fast kernels)."""
    if embeds.shape[0] != 1:
        raise ValueError("compact_text supports batch size 1")
    kept = mask[0].nonzero().flatten()
    return embeds[:, kept.to(embeds.device)], kept.cpu()


class Krea2Capture:
    """Only record matching conditional embeddings. Chunking independent query rows bounds
    peak memory when the attention kernel materialises the logits."""

    def __init__(
        self,
        transformer,
        recorder: AttentionRecorder,
        cond_embeds: torch.Tensor | None = None,
        drop_full_mask: bool = True,
        attn_chunk: int | None = None,
    ) -> None:
        self.model = transformer
        self.attn_chunk = attn_chunk
        self.rec = recorder
        self.cond = cond_embeds
        self.drop_full_mask = drop_full_mask
        self._handles: list = []
        self._orig = None

    def _pre_forward(self, module, args, kwargs):
        names = ["hidden_states", "encoder_hidden_states", "timestep", "position_ids", "encoder_attention_mask"]
        bound = dict(zip(names, args))
        bound.update({k: v for k, v in kwargs.items() if k in names})
        hidden, text = bound["hidden_states"], bound["encoder_hidden_states"]
        mask = bound.get("encoder_attention_mask")
        if hidden.shape[0] != 1:
            raise ValueError("attention capture supports batch size 1")
        if mask is not None and self.drop_full_mask and bool(mask.all()):
            mask = None
            if "encoder_attention_mask" in kwargs:
                kwargs["encoder_attention_mask"] = None
            else:
                args = args[:4] + (None,) + args[5:]
        text_len, n_image = text.shape[1], hidden.shape[1]
        pos = bound["position_ids"][text_len:]
        grid = (int(pos[:, 1].max()) + 1, int(pos[:, 2].max()) + 1)
        if grid[0] * grid[1] != n_image:
            raise ValueError(f"position ids describe a {grid} grid but there are {n_image} image tokens")
        key_valid = None
        if mask is not None:
            key_valid = torch.cat([mask[0].bool(), mask.new_ones(n_image, dtype=torch.bool)])
        is_cond = self.cond is None or (
            text.shape == self.cond.shape and torch.equal(text, self.cond.to(text.device, text.dtype))
        )
        self.rec.begin_call(is_cond, Layout(slice(text_len, text_len + n_image), 0, text_len, grid, key_valid))
        return args, kwargs

    def _post_forward(self, module, args, output):
        self.rec.end_call()

    def _block_pre(self, index):
        def hook(module, args):
            self.rec.layer = index

        return hook

    def _block_post(self, module, args, output):
        self.rec.layer = None
        self.rec.head_weights = None

    def _gate_hook(self, block):
        def hook(module, args, output):
            if self.rec.wants() and self.rec.head_weighting == "gate":
                lay = self.rec.layout
                g = torch.sigmoid(output[0, lay.image].float())
                self.rec.head_weights = g.unflatten(-1, (block.attn.num_heads, -1)).mean(-1).T  # [H, N]

        return hook

    def _dispatch(self, query, key, value, *args, **kwargs):
        c = self.attn_chunk
        if c and query.shape[1] > c:
            out = torch.cat(
                [self._orig(query[:, i : i + c], key, value, *args, **kwargs) for i in range(0, query.shape[1], c)],
                dim=1,
            )
        else:
            out = self._orig(query, key, value, *args, **kwargs)
        if self.rec.wants():
            # [B, S, H, D] -> [H, S, D]
            self.rec.record(query[0].transpose(0, 1), key[0].transpose(0, 1), kwargs.get("scale"))
        return out

    def __enter__(self):
        self._orig = tk.dispatch_attention_fn
        tk.dispatch_attention_fn = self._dispatch
        m = self.model
        self._handles.append(m.register_forward_pre_hook(self._pre_forward, with_kwargs=True))
        self._handles.append(m.register_forward_hook(self._post_forward))
        for i, block in enumerate(m.transformer_blocks):
            self._handles.append(block.register_forward_pre_hook(self._block_pre(i)))
            self._handles.append(block.register_forward_hook(self._block_post))
            self._handles.append(block.attn.to_gate.register_forward_hook(self._gate_hook(block)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        tk.dispatch_attention_fn = self._orig
        self.rec.end_call()
        return False
