from __future__ import annotations

import re
from pathlib import Path

from .heatmap import aggregate, overlay, sheet
from .trace import Trace

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "and", "or", "with", "wearing", "is", "are", "for",
    "by", "from", "into", "onto", "over", "under", "next", "its", "his", "her", "their", "this", "that",
}


def default_words(prompt: str) -> list[str]:
    seen: dict[str, None] = {}
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", prompt):
        lw = w.lower()
        if re.search("[a-z]", lw) and lw not in STOPWORDS:
            seen[lw] = None
    return list(seen)


def output_names(words) -> dict[str, str]:
    names = {}
    used = {"sheet", "image"}
    for word in dict.fromkeys(words):
        base = re.sub(r"[^A-Za-z0-9_-]+", "_", word).strip("_") or "word"
        candidate = base
        index = 1
        while (
            candidate.casefold() in used
            or candidate.casefold().endswith(("_by_layer", "_by_step"))
            or re.fullmatch(r"at_[0-9]+_[0-9]+", candidate, re.IGNORECASE)
        ):
            index += 1
            candidate = f"{base}-{index}"
        used.add(candidate.casefold())
        names[word] = candidate
    return names


def render(
    trace: Trace,
    words: list[str] | None,
    out_dir: str | Path,
    *,
    steps: list[int] | None = None,
    layers: list[int] | None = None,
    clip: float | None = None,
    sweeps: bool = True,
    panel: int = 384,
    smooth: float = 0.0,
) -> list[Path]:
    """Step and layer numbers come from the trace and may differ from their axis indices."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    words = list(dict.fromkeys(words or default_words(trace.prompt)))
    names = output_names(words)
    widx = trace.word_indices(words)
    si = [trace.steps.index(s) for s in steps] if steps is not None else None
    li = [trace.layers.index(l) for l in layers] if layers is not None else None
    agg = aggregate(trace.maps, trace.grid, widx, si, li, smooth=smooth)
    written: list[Path] = []

    small = trace.image.resize((panel, panel * trace.image.height // trace.image.width))
    panels = [("image", small)]
    for w in words:
        ov = overlay(trace.image, agg[w], clip_percentile=clip)
        p = out / f"{names[w]}.png"
        ov.save(p)
        written.append(p)
        panels.append((w, ov.resize(small.size)))
    p = out / "sheet.png"
    sheet(panels, cols=min(4, len(panels))).save(p)
    written.append(p)

    if sweeps:
        sigmas = trace.meta.get("sigmas") or []
        for w in words:
            by_layer = []
            for j, layer in enumerate(trace.layers):
                m = aggregate(trace.maps, trace.grid, {w: widx[w]}, si, [j], smooth=smooth)[w]
                by_layer.append((f"block {layer}", overlay(small, m, clip_percentile=clip)))
            p = out / f"{names[w]}_by_layer.png"
            sheet(by_layer, cols=7).save(p)
            written.append(p)
            by_step = []
            for j, step in enumerate(trace.steps):
                m = aggregate(trace.maps, trace.grid, {w: widx[w]}, [j], li, smooth=smooth)[w]
                label = f"step {step}" + (f"  sigma {sigmas[step]:.2f}" if step < len(sigmas) else "")
                by_step.append((label, overlay(small, m, clip_percentile=clip)))
            p = out / f"{names[w]}_by_step.png"
            sheet(by_step, cols=min(7, len(by_step))).save(p)
            written.append(p)
    return written
