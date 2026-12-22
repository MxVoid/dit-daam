from __future__ import annotations

from dataclasses import dataclass

import torch

from .core import reduce_heads, text_attention_maps

HEAD_WEIGHTINGS = ("mean", "gate")


@dataclass
class Layout:
    """Joint attention layout for one sample."""

    image: slice
    text_start: int
    text_len: int
    grid: tuple[int, int]
    key_valid: torch.Tensor | None = None  # [seq] bool, None when every key is valid

    @property
    def text_keys(self) -> torch.Tensor:
        idx = torch.arange(self.text_start, self.text_start + self.text_len)
        if self.key_valid is not None:
            idx = idx[self.key_valid[idx].cpu()]
        return idx


class AttentionRecorder:
    """Token positions start after any dropped prefix. Keep one CPU map per step and layer."""

    def __init__(
        self,
        token_positions: list[int],
        *,
        layers: set[int] | None = None,
        steps: set[int] | None = None,
        mode: str = "all",
        head_weighting: str = "mean",
        head_chunk: int = 8,
        store_dtype: torch.dtype = torch.float16,
        variants: list[tuple[str, str]] | None = None,
    ) -> None:
        variants = list(variants) if variants else [(mode, head_weighting)]
        for m, h in variants:
            if h not in HEAD_WEIGHTINGS:
                raise ValueError(f"head_weighting must be one of {HEAD_WEIGHTINGS}")
        self.variants = variants
        self.variant_names = [f"{m}-{h}" for m, h in variants]
        self.token_positions = list(token_positions)
        self.layers = None if layers is None else set(layers)
        self.steps = None if steps is None else set(steps)
        self.mode = variants[0][0]
        # "gate" if any variant needs the per-head gate (the Krea capture then computes it)
        self.head_weighting = "gate" if any(h == "gate" for _, h in variants) else "mean"
        self.head_chunk = head_chunk
        self.store_dtype = store_dtype
        self.maps: dict[tuple[int, int], torch.Tensor] = {}
        self.step = -1
        self.active = False
        self.layer: int | None = None
        self.layout: Layout | None = None
        self.head_weights: torch.Tensor | None = None
        self.grid: tuple[int, int] | None = None

    def begin_call(self, is_cond: bool, layout: Layout) -> None:
        if is_cond:
            self.step += 1
        self.active = is_cond
        self.layout = layout
        self.grid = layout.grid

    def end_call(self) -> None:
        self.active = False
        self.layer = None
        self.head_weights = None

    def wants(self) -> bool:
        return (
            self.active
            and self.layer is not None
            and (self.layers is None or self.layer in self.layers)
            and (self.steps is None or self.step in self.steps)
        )

    def record(self, q: torch.Tensor, k: torch.Tensor, scale: float | None = None) -> None:
        """q, k: ``[heads, seq, head_dim]`` as the attention kernel sees them."""
        lay = self.layout
        select = torch.tensor([lay.text_start + p for p in self.token_positions])
        if scale is not None and scale != q.shape[-1] ** -0.5:
            q = q * (scale * q.shape[-1] ** 0.5)
        probs = {}
        for (mode, heads), name in zip(self.variants, self.variant_names):
            if mode not in probs:
                probs[mode] = text_attention_maps(
                    q,
                    k,
                    lay.image,
                    select,
                    mode=mode,
                    key_valid=lay.key_valid,
                    text_keys=lay.text_keys if mode == "text" else None,
                    head_chunk=self.head_chunk,
                )
            weights = self.head_weights if heads == "gate" else None
            reduced = reduce_heads(probs[mode], weights)  # [n_image, n_tokens]
            self.maps[(name, self.step, self.layer)] = reduced.T.to(self.store_dtype).cpu()

    def stacked(self, variant: str | None = None) -> tuple[list[int], list[int], torch.Tensor]:
        """Return (steps, layers, maps[S, L, n_tokens, n_image]) as float32 for one variant
        (default: the first)."""
        name = variant or self.variant_names[0]
        mine = {(s, l): m for (v, s, l), m in self.maps.items() if v == name}
        if not mine:
            raise RuntimeError(f"nothing was captured for variant {name!r}")
        steps = sorted({s for s, _ in mine})
        layers = sorted({l for _, l in mine})
        first = next(iter(mine.values()))
        out = torch.zeros(len(steps), len(layers), *first.shape)
        for (s, l), m in mine.items():
            out[steps.index(s), layers.index(l)] = m.float()
        return steps, layers, out
