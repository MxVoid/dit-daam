"""Keep one running sum per image instead of retaining every layer and step."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .capture import Layout
from .core import mean_text_attention


def parse_blocks(spec: str | None) -> set[int] | None:
    """``"1-5,23-26"`` -> ``{1, ..., 5, 23, ..., 26}``; empty, ``None`` or ``"all"`` -> ``None`` (every block)."""
    if spec is None or not spec.strip() or spec.strip().lower() == "all":
        return None
    if len(spec) > 4096:
        raise ValueError("block selection is too long")
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        try:
            lo, hi = int(lo), int(hi) if sep else int(lo)
        except ValueError:
            raise ValueError(f"blocks must look like '1-5,23-26', got {spec!r}") from None
        if hi < lo:
            raise ValueError(f"block range {part!r} runs backwards")
        if not 0 <= lo <= hi < 256:
            raise ValueError("choose block numbers between 0 and 255")
        out.update(range(lo, hi + 1))
    return out


def fits(grid: tuple[int, int], size: tuple[int, int]) -> bool:
    # Both supported models decode one image token per 16x16 pixels.
    gh, gw = grid
    return size == (gw * 16, gh * 16)


def text_bias(mask, batch_index: int, layout: Layout, q_len: int, k_len: int):
    """The part of an attention mask that covers (image queries, text keys), for one sample."""
    if mask is None:
        return None
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.shape[-1] != k_len:
        return None
    m = mask[batch_index if mask.shape[0] > 1 else 0]  # [H or 1, Lq or 1, Lk]
    if m.shape[-2] == q_len:
        m = m[:, layout.image]
    return m[..., layout.text_start : layout.text_start + layout.text_len]


@dataclass
class Record:
    run: int
    image: int
    grid: tuple[int, int]
    text_len: int
    total: torch.Tensor  # [n_text, n_image], on the model's device
    count: int = 0
    blocks: set = field(default_factory=set)
    steps: set = field(default_factory=set)
    meta: dict = field(default_factory=dict)

    def maps(self) -> torch.Tensor:
        return (self.total / max(self.count, 1)).float().cpu()


class LiveCapture:
    """A capture failure only disables the current sampling pass."""

    def __init__(self, blocks: set[int] | None = None, every: int = 1, head_chunk: int = 8, max_runs: int = 8) -> None:
        self.blocks = None if blocks is None else set(blocks)
        self.every = max(1, int(every))
        self.head_chunk = head_chunk
        self.max_runs = max_runs
        self.enabled = True
        self._failed = False
        self.records: list[Record] = []
        self.problems: list[str] = []
        self.run = -1
        self._meta: dict = {}

    @property
    def active(self) -> bool:
        return self.enabled and not self._failed

    def begin_run(self, meta: dict | None = None) -> None:
        self.run += 1
        self._failed = False
        self.problems = []
        self._meta = dict(meta or {})
        oldest = self.run - self.max_runs + 1
        self.records = [r for r in self.records if r.run >= oldest]

    def end_run(self) -> None:
        pass

    def wants(self, step: int, block: int | None) -> bool:
        return (
            self.active
            and step % self.every == 0
            and (self.blocks is None or block is None or block in self.blocks)
        )

    def observe(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        layout: Layout,
        *,
        step: int,
        block: int,
        image: int = 0,
        scale: float | None = None,
        bias: torch.Tensor | None = None,
    ) -> None:
        """Add one attention call of one sample. ``q [Hq, Lq, D]`` and ``k [Hk, Lk, D]`` as the kernel sees
        them; ``layout.image`` indexes the queries, the text block indexes the keys. ``bias`` (bool = allowed,
        float = added) covers the text block's keys."""
        if not self.wants(step, block):
            return
        if self.run < 0:
            self.begin_run()
        text = slice(layout.text_start, layout.text_start + layout.text_len)
        if layout.key_valid is not None:
            valid = layout.key_valid[text].to(k.device)
            bias = valid if bias is None else (bias & valid if bias.dtype == torch.bool else bias.masked_fill(~valid, float("-inf")))
        maps = mean_text_attention(q[:, layout.image], k[:, text], scale=scale, bias=bias, head_chunk=self.head_chunk).T
        rec = self._record(image, layout, maps)
        rec.total += maps
        rec.count += 1
        rec.blocks.add(block)
        rec.steps.add(step)

    def _record(self, image: int, layout: Layout, like: torch.Tensor) -> Record:
        for r in reversed(self.records):
            if r.run != self.run:
                break
            if r.image == image and r.grid == tuple(layout.grid) and r.text_len == layout.text_len:
                return r
        rec = Record(self.run, image, tuple(layout.grid), layout.text_len, torch.zeros_like(like), meta=dict(self._meta))
        self.records.append(rec)
        return rec

    def last(self, image: int = 0, run: int = -1) -> Record | None:
        """The record of ``image`` in a run: ``-1`` the newest run, ``-2`` the one before, a number >= 0 that
        run exactly. With several records (different prompts in one run) the one observed most."""
        if run < 0:
            run = self.run + 1 + run
        found = [r for r in self.records if r.run == run and r.image == image]
        return max(found, key=lambda r: r.count) if found else None

    def for_picture(self, size: tuple[int, int], image: int = 0) -> Record | None:
        """A hires pass can finish before the original sheet is drawn. Match by size, but never
        substitute an older pass when the newest pass captured nothing."""
        if self.last(image) is None:
            return None
        for run in sorted({r.run for r in self.records}, reverse=True):
            rec = self.last(image, run)
            if rec is not None and fits(rec.grid, size):
                return rec
        return None

    def note(self, message: str) -> None:
        if message not in self.problems:
            self.problems.append(message)

    def fail(self, exc: BaseException) -> None:
        self._failed = True
        self.records = [r for r in self.records if r.run != self.run]
        self.note(f"heatmap capture stopped: {type(exc).__name__}: {exc}")
