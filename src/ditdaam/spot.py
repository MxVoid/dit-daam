from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from PIL import Image, ImageDraw

from .align import word_positions
from .heatmap import overlay, sheet
from .render import default_words
from .sheet import check_image, panel_size


def prompt_words(prompt: str, offsets: Sequence) -> dict[str, list[int]]:
    words = default_words(prompt)
    if len(words) > 1024:
        raise ValueError("spot ranking supports up to 1024 distinct words")
    found, _ = word_positions(prompt, offsets, words)
    return found


def cell_at(x: float, y: float, size: tuple[int, int], grid: tuple[int, int]) -> tuple[int, int]:
    """Pixel ``(x, y)`` of a picture of ``size = (width, height)`` -> ``(row, col)`` of the token grid."""
    (w, h), (gh, gw) = size, grid
    row = min(gh - 1, max(0, math.floor(y * gh / h)))
    col = min(gw - 1, max(0, math.floor(x * gw / w)))
    return row, col


def spot_pixel(x: float, y: float, size: tuple[int, int]) -> tuple[int, int]:
    """The pixel ``(x, y)`` falls in; ``ValueError`` outside the picture instead of ranking its edge."""
    w, h = size
    if not (0 <= x < w and 0 <= y < h):  # also false for nan
        raise ValueError(f"spot {x},{y} is outside the {w}x{h} picture")
    return int(x), int(y)


def words_at(grids: dict[str, torch.Tensor], cell: tuple[int, int]) -> list[tuple[str, float, float]]:
    """Rank by local share minus average share. Lift alone favours tiny, isolated peaks."""
    row, col = cell
    out = []
    for word, g in grids.items():
        share = float(g[row, col])
        mean = float(g.mean())
        out.append((word, share / mean if mean > 0 else 0.0, share, share - mean))
    return [t[:3] for t in sorted(out, key=lambda t: -t[3])]


def mark_spot(image: Image.Image, xy: tuple[float, float]) -> Image.Image:
    out = image.convert("RGB")
    x, y = xy
    r = max(5, min(out.size) // 40)
    ring, edge = max(1, r // 4), max(2, r // 5)
    d = ImageDraw.Draw(out)
    d.ellipse((x - r - edge, y - r - edge, x + r + edge, y + r + edge), outline=(0, 0, 0), width=ring + 2 * edge)
    d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 0), width=ring)
    return out


def ranked_text(ranked: Sequence[tuple[str, float, float]]) -> str:
    width = max([4] + [len(w) for w, _, _ in ranked])
    lines = [f"{'word':<{width}}  {'lift':>6}  {'share':>6}"]
    lines += [f"{w:<{width}}  {lift:>5.2f}x  {100 * share:>5.1f}%" for w, lift, share in ranked]
    return "\n".join(lines)


def spot_sheet(image: Image.Image, grids: dict[str, torch.Tensor], xy: tuple[float, float], top: int = 6,
               alpha: float = 0.6, panel: int = 384, *, ranked=None) -> tuple[Image.Image, list[tuple[str, float, float]]]:
    w, h = image.size
    x, y = spot_pixel(xy[0], xy[1], (w, h))
    if ranked is None:
        ranked = words_at(grids, cell_at(x, y, image.size, next(iter(grids.values())).shape)) if grids else []
    ranked = ranked[:max(0, top)]
    check_image(image.size, max(1, len(ranked)))
    small = panel_size(image.size, panel)
    # drawn after the resize, which would blur the ring's edges away
    marked = mark_spot(image.resize(small), ((x + 0.5) * small[0] / w, (y + 0.5) * small[1] / h))
    panels = [(f"spot {x},{y}", marked)]
    panels += [(f"{word} {lift:.1f}x", overlay(image, grids[word], alpha=alpha).resize(small)) for word, lift, _ in ranked]
    return sheet(panels, cols=min(5, len(panels))), ranked
