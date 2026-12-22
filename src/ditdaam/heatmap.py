from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# inferno-like colour stops (position, rgb)
_STOPS = np.array(
    [
        [0.00, 0, 0, 4],
        [0.15, 31, 12, 72],
        [0.30, 85, 15, 109],
        [0.45, 136, 34, 106],
        [0.60, 186, 54, 85],
        [0.72, 227, 89, 51],
        [0.84, 249, 140, 10],
        [0.93, 249, 201, 50],
        [1.00, 252, 255, 164],
    ],
    dtype=np.float64,
)


def blur(m: torch.Tensor, sigma: float) -> torch.Tensor:
    """Reflect at grid edges so smoothing does not fade the border."""
    if not sigma or sigma <= 0:
        return m
    full = max(1, round(3 * sigma))
    t = m[None, None]
    for axis, size in ((3, m.shape[1]), (2, m.shape[0])):
        if size == 1:
            continue
        r = min(full, size)
        x = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-(x**2) / (2 * sigma**2))
        k = (k / k.sum()).to(m.dtype)
        if full < size:
            pad = (r, r, 0, 0) if axis == 3 else (0, 0, r, r)
            padded = F.pad(t, pad, mode="reflect")
        else:  # grid no wider than the kernel radius: mirror including the edge cell (reflect cannot)
            head, tail = t.narrow(axis, 0, r).flip(axis), t.narrow(axis, size - r, r).flip(axis)
            padded = torch.cat((head, t, tail), dim=axis)
        t = F.conv2d(padded, k.view(1, 1, 1, -1) if axis == 3 else k.view(1, 1, -1, 1))
    return t[0, 0]


def aggregate(
    maps: torch.Tensor,
    grid: tuple[int, int],
    words: dict[str, Sequence[int]],
    steps: Sequence[int] | None = None,
    layers: Sequence[int] | None = None,
    smooth: float = 0.0,
) -> dict[str, torch.Tensor]:
    """``maps [S, L, T, N]`` -> ``{word: [gh, gw]}``: mean over the chosen steps and layers (indices into
    the S and L axes), summed over the word's tokens (indices into T), reshaped row-major to the grid,
    optionally Gaussian-smoothed on the grid (``smooth`` = sigma in grid cells)."""
    # Single-step and single-layer sweeps can use views of the trace.
    sub = maps
    if steps is not None:
        sub = sub.narrow(0, steps[0], 1) if len(steps) == 1 else sub[list(steps)]
    if layers is not None:
        sub = sub.narrow(1, layers[0], 1) if len(layers) == 1 else sub[:, list(layers)]
    mean = sub.float().mean((0, 1))  # [T, N]
    gh, gw = grid
    return {w: blur(mean[list(idx)].sum(0).reshape(gh, gw), smooth) for w, idx in words.items()}


def upsample(m: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bicubic resize of a ``[h, w]`` map to ``size=(H, W)``; negative ringing clamped to zero."""
    up = F.interpolate(m.float()[None, None], size=size, mode="bicubic", align_corners=False)[0, 0]
    return up.clamp_min(0)


def normalize(m: torch.Tensor, clip_percentile: float | None = None, eps: float = 1e-12) -> torch.Tensor:
    """Min-max scale to [0, 1]. ``clip_percentile`` first caps outliers (e.g. one hot patch)."""
    m = m.float()
    if clip_percentile is not None:
        hi = torch.quantile(m.flatten(), clip_percentile / 100.0)
        m = m.clamp(max=float(hi))
    lo, hi = m.min(), m.max()
    if float(hi - lo) < eps:
        return torch.zeros_like(m)
    return (m - lo) / (hi - lo)


def colorize(m01: torch.Tensor | np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(m01, dtype=np.float64), 0, 1)
    rgb = np.stack([np.interp(x, _STOPS[:, 0], _STOPS[:, c]) for c in (1, 2, 3)], -1)
    return rgb.round().astype(np.uint8)


def overlay(
    image: Image.Image, heat: torch.Tensor, alpha: float = 0.6, clip_percentile: float | None = None
) -> Image.Image:
    mask = normalize(upsample(heat, (image.height, image.width)), clip_percentile)
    return overlay_mask(image, mask, alpha)


def overlay_mask(image: Image.Image, mask: torch.Tensor, alpha: float) -> Image.Image:
    color = colorize(mask).astype(np.float32)
    base = np.asarray(image if image.mode == "RGB" else image.convert("RGB"), dtype=np.float32)
    out = base * (1 - alpha) + color * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def sheet(panels: Sequence[tuple[str, Image.Image]], cols: int = 4, label_px: int | None = None) -> Image.Image:
    pw, ph = panels[0][1].size
    label_px = label_px or max(14, ph // 16)
    rows = (len(panels) + cols - 1) // cols
    cols = min(cols, len(panels))
    canvas = Image.new("RGB", (cols * pw, rows * (ph + label_px)), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    font = _font(int(label_px * 0.75))
    for i, (label, img) in enumerate(panels):
        x, y = (i % cols) * pw, (i // cols) * (ph + label_px)
        canvas.paste(img if img.size == (pw, ph) else img.resize((pw, ph)), (x, y + label_px))
        draw.text((x + 6, y + label_px * 0.1), label, fill=(235, 235, 235), font=font)
    return canvas
