from __future__ import annotations

import re
from collections.abc import Sequence

import torch
from PIL import Image, ImageDraw

from .align import word_positions
from .heatmap import _font, blur, normalize, sheet, upsample
from .heatmap import overlay_mask as overlay
from .render import default_words


def check_image(size, count=1):
    w, h = size
    if min(w, h) < 1 or max(w, h) > 8192 or w * h > 16 * 1024**2:
        raise ValueError("image is too large for heatmaps")
    if count > 64 or w * h * count > 64 * 1024**2:
        raise ValueError("too many full-size heatmaps, select fewer words or a smaller batch")


def panel_size(size, panel):
    w, h = size
    return (panel, max(1, min(4 * panel, panel * h // w)))


def pick_words(prompt: str, words: str | Sequence[str] | None, max_words: int = 8) -> list[str]:
    if not 1 <= max_words <= 64 or (words and len(words) > (65536 if isinstance(words, str) else 64)):
        raise ValueError("select between 1 and 64 words")
    if isinstance(words, str):
        words = re.split(r"[,\n]", words)
    picked = [w.strip() for w in (words or []) if w and w.strip()]
    if len(picked) > 64 or sum(map(len, picked)) > 65536:
        raise ValueError("select at most 64 words or phrases")
    return picked or default_words(prompt)[:max_words]


def word_maps(maps: torch.Tensor, grid: tuple[int, int], positions: dict[str, Sequence[int]], smooth: float = 1.0) -> dict[str, torch.Tensor]:
    """Sum a word's token rows before smoothing on the image grid."""
    gh, gw = grid
    if len(positions) * gh * gw > 64 * 1024**2:
        raise ValueError("too many words for this map grid")
    return {w: blur(maps[list(idx)].sum(0).reshape(gh, gw).float(), smooth) for w, idx in positions.items()}


def _note(size: tuple[int, int], text: str) -> Image.Image:
    img = Image.new("RGB", size, (18, 18, 20))
    ImageDraw.Draw(img).multiline_text((8, 8), text, fill=(235, 235, 235), font=_font(max(11, size[1] // 14)))
    return img


def render_sheet(
    image: Image.Image,
    wmaps: dict[str, torch.Tensor],
    *,
    alpha: float = 0.6,
    missing: Sequence[str] = (),
    panel: int = 384,
) -> tuple[Image.Image, list[Image.Image], torch.Tensor]:
    w, h = image.size
    check_image(image.size, max(1, len(wmaps)))
    if not wmaps:
        return image.copy(), [], torch.zeros(0, h, w)
    masks = torch.empty((len(wmaps), h, w), dtype=torch.float32)
    overlays = []
    for mask, grid in zip(masks, wmaps.values()):
        mask.copy_(normalize(upsample(grid, (h, w))))
        overlays.append(overlay(image, mask, alpha))
    small = panel_size(image.size, panel)
    panels = [("image", image.resize(small))] + [(word, ov.resize(small)) for word, ov in zip(wmaps, overlays)]
    if missing:
        panels.append(("not found", _note(small, "not in the prompt:\n" + "\n".join(missing))))
    return sheet(panels, cols=min(5, len(panels))), overlays, masks


def draw(
    image: Image.Image,
    maps: torch.Tensor,
    grid: tuple[int, int],
    prompt: str,
    offsets: Sequence,
    words: str | Sequence[str] | None,
    max_words: int = 8,
    smooth: float = 1.0,
    alpha: float = 0.6,
) -> tuple[Image.Image, list[Image.Image], torch.Tensor]:
    found, missing = word_positions(prompt, offsets, pick_words(prompt, words, max_words))
    return draw_matches(image, maps, grid, found, missing, smooth, alpha)


def draw_matches(image, maps, grid, found, missing, smooth, alpha):
    check_image(image.size, max(1, len(found)))
    return render_sheet(image, word_maps(maps, grid, found, smooth), alpha=alpha, missing=missing)
