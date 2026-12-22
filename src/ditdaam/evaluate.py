"""CLIPSeg masks are approximate references. Scores compare maps on the same token grid."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .heatmap import aggregate
from .trace import Trace


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    # Each tie group occupies consecutive ranks ending at its cumulative count.
    ranks = (counts.cumsum() - (counts - 1) / 2)[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def mass_in_mask(m: torch.Tensor, mask: torch.Tensor) -> float:
    m = m.float().clamp_min(0)
    total = float(m.sum())
    return float(m[mask].sum()) / total if total > 0 else float("nan")


def pointing(m: torch.Tensor, mask: torch.Tensor) -> float:
    return float(mask.flatten()[int(m.flatten().argmax())])


def grid_labels(mask: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Image-resolution mask -> boolean grid: a cell counts if at least half of it is covered."""
    cover = F.adaptive_avg_pool2d(mask.float()[None, None], grid)[0, 0]
    return cover >= 0.5


def _score(m: torch.Tensor, mask: torch.Tensor) -> dict:
    return {
        "auroc": auroc(m, mask),
        "mass": mass_in_mask(m, mask),
        "area": float(mask.float().mean()),
        "point": pointing(m, mask),
    }


def score_trace(trace: Trace, masks: dict, smooth: float = 0.0) -> dict:
    """``masks``: label -> boolean mask at grid resolution ``trace.grid`` (see :func:`grid_labels`), where
    the label is the prompt word whose map is scored; or label -> ``(map_word, mask)`` to score one word's
    map against another region (e.g. ``"red->bottle": ("red", bottle_mask)`` for attribute leakage)."""
    items = {lab: (v if isinstance(v, tuple) else (lab, v)) for lab, v in masks.items()}
    widx = trace.word_indices(sorted({mw for mw, _ in items.values()}))
    res: dict[str, list] = {"per_map": [], "by_layer": [], "by_step": [], "overall": []}
    for w, (map_word, mask) in items.items():
        tok = {w: widx[map_word]}
        for si, step in enumerate(trace.steps):
            for li, layer in enumerate(trace.layers):
                m = aggregate(trace.maps, trace.grid, tok, [si], [li], smooth=smooth)[w]
                res["per_map"].append({"word": w, "step": step, "layer": layer, **_score(m, mask)})
        for li, layer in enumerate(trace.layers):
            m = aggregate(trace.maps, trace.grid, tok, None, [li], smooth=smooth)[w]
            res["by_layer"].append({"word": w, "layer": layer, **_score(m, mask)})
        for si, step in enumerate(trace.steps):
            m = aggregate(trace.maps, trace.grid, tok, [si], None, smooth=smooth)[w]
            res["by_step"].append({"word": w, "step": step, **_score(m, mask)})
        m = aggregate(trace.maps, trace.grid, tok, smooth=smooth)[w]
        res["overall"].append({"word": w, **_score(m, mask)})
    return res


def best_layers(res: dict, k: int = 5, metric: str = "auroc") -> list[tuple[int, float]]:
    """Blocks ranked by the metric averaged over words. Cross pairs (labels with ``->``, where a low score
    can be the desired outcome) are left out."""
    per: dict[int, list[float]] = {}
    for r in res["by_layer"]:
        if "->" not in r["word"] and not math.isnan(r[metric]):
            per.setdefault(r["layer"], []).append(r[metric])
    ranked = sorted(((l, float(np.mean(v))) for l, v in per.items()), key=lambda x: -x[1])
    return ranked[:k]


def clipseg_masks(image, words: list[str], *, model_id: str = "CIDAS/clipseg-rd64-refined",
                  threshold: float = 0.5, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Soft CLIPSeg probabilities thresholded to masks at image resolution (H, W). If nothing passes the
    threshold the mask falls back to cells above half the word's maximum probability."""
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    processor = CLIPSegProcessor.from_pretrained(model_id)
    model = CLIPSegForImageSegmentation.from_pretrained(model_id).to(device).eval()
    inputs = processor(text=words, images=[image] * len(words), padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    if logits.ndim == 2:
        logits = logits[None]
    probs = torch.sigmoid(logits.float().cpu())
    probs = F.interpolate(probs[:, None], size=(image.height, image.width), mode="bilinear", align_corners=False)[:, 0]
    out = {}
    for w, p in zip(words, probs):
        mask = p > threshold
        if mask.float().mean() < 0.002:
            mask = p > 0.5 * float(p.max())
        out[w] = mask
    return out
