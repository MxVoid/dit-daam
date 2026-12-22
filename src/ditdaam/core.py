"""Fused kernels omit the attention matrix. Recompute only image queries, in head chunks."""

from __future__ import annotations

import math

import torch

MODES = ("all", "text")


def text_attention_maps(
    q: torch.Tensor,
    k: torch.Tensor,
    image: slice,
    select: torch.Tensor,
    *,
    mode: str = "all",
    key_valid: torch.Tensor | None = None,
    text_keys: torch.Tensor | None = None,
    head_chunk: int = 8,
) -> torch.Tensor:
    """Use post-RoPE [heads, sequence, dimension] queries and keys with matching head counts.
    Normalise over all valid keys or only text keys before selecting the requested columns.
    The result has shape [heads, image tokens, selected tokens]."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "text" and text_keys is None:
        raise ValueError("mode='text' needs text_keys (positions of every valid text token)")
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("q and k must be [heads, seq, head_dim]")

    device = q.device
    select = select.to(device)
    scale = 1.0 / math.sqrt(q.shape[-1])
    q_img = q[:, image]
    heads = q.shape[0]

    if mode == "text":
        text_keys = text_keys.to(device)
        # where each selected position sits inside text_keys
        where = (text_keys[None, :] == select[:, None]).float().argmax(-1)
        if not torch.equal(text_keys[where], select):
            raise ValueError("every selected position must be one of text_keys")

    if key_valid is not None:
        key_valid = key_valid.to(device)
    out = []
    for h0 in range(0, heads, head_chunk):
        qh = q_img[h0 : h0 + head_chunk].float()
        if mode == "all":
            logits = qh @ k[h0 : h0 + head_chunk].float().transpose(-1, -2) * scale
            if key_valid is not None:
                logits = logits.masked_fill(~key_valid, float("-inf"))
            lse = logits.logsumexp(-1, keepdim=True)
            out.append((logits[..., select] - lse).exp())
        else:
            logits = qh @ k[h0 : h0 + head_chunk, text_keys].float().transpose(-1, -2) * scale
            out.append(logits.softmax(-1)[..., where])
        del logits
    return torch.cat(out, 0)


def reduce_heads(probs: torch.Tensor, weights: torch.Tensor | None = None, eps: float = 1e-12) -> torch.Tensor:
    """Krea 2 gate weights vary per head and image token."""
    if weights is None:
        return probs.mean(0)
    w = weights.to(probs.dtype).unsqueeze(-1)
    return (probs * w).sum(0) / w.sum(0).clamp_min(eps)


def mean_text_attention(
    q_img: torch.Tensor,
    k_txt: torch.Tensor,
    *,
    scale: float | None = None,
    bias: torch.Tensor | None = None,
    head_chunk: int = 8,
) -> torch.Tensor:
    """Return [image tokens, text tokens] averaged over query heads. Grouped queries share keys.
    Boolean bias permits keys, floating bias adds to logits. Fully masked rows stay zero."""
    heads, key_heads = q_img.shape[0], k_txt.shape[0]
    if heads % key_heads:
        raise ValueError(f"{heads} query heads are not a multiple of {key_heads} key heads")
    scale = q_img.shape[-1] ** -0.5 if scale is None else scale
    k_all = k_txt.float()
    if heads != key_heads:
        k_all = k_all.repeat_interleave(heads // key_heads, 0)
    blocked = None
    if bias is not None:
        if bias.dtype == torch.bool:
            blocked = ~bias
        else:
            bias = bias.float()
    per_head = bias is not None and bias.ndim == 3 and bias.shape[0] == heads
    total = torch.zeros(q_img.shape[1], k_txt.shape[1], dtype=torch.float32, device=q_img.device)
    for h0 in range(0, heads, head_chunk):
        h1 = min(h0 + head_chunk, heads)
        logits = q_img[h0:h1].float() @ k_all[h0:h1].transpose(-1, -2) * scale
        if blocked is not None:
            logits.masked_fill_(blocked[h0:h1] if per_head else blocked, float("-inf"))
        elif bias is not None:
            logits += bias[h0:h1] if per_head else bias
        probs = logits.softmax(-1)
        if bias is not None:
            probs.nan_to_num_(0.0)  # an image token that sees no text key
        total += probs.sum(0)
        del logits, probs
    return total / heads
