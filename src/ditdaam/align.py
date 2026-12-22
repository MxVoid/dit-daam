"""Align the host's decoded tokens to the original prompt, including any template changes."""

from __future__ import annotations

import numbers
import os
from collections.abc import Callable, Sequence

from .tokens import Offset, WordNotFound, word_token_positions

_INCOMPLETE = "�"  # what a decoder prints for a character whose bytes are not all there yet


def token_pieces(decode: Callable[[list[int]], str], ids: Sequence) -> list[str]:
    """The text each token adds, by decoding growing prefixes. A character split over several tokens goes to
    the token that completes it. Entries that are not token ids (embeddings, images) add nothing."""
    pieces: list[str] = []
    seen: list[int] = []
    prev = ""
    for t in ids:
        if isinstance(t, bool) or not isinstance(t, numbers.Integral):
            pieces.append("")
            continue
        seen.append(int(t))
        text = decode(seen).rstrip(_INCOMPLETE)
        pieces.append(text[len(prev) :])
        if len(text) > len(prev):
            prev = text
    return pieces


def _find(text: str, prompt: str, template: str | None = None) -> tuple[int, int, int] | None:
    """(start in text, length, offset of the match inside ``prompt``). With ``template`` (the same text around
    an empty prompt) only a match where the prompt was inserted counts: a template may contain the prompt's
    words ("background" in Krea 2's system prompt)."""
    stripped = prompt.strip()
    lead = len(prompt) - len(prompt.lstrip())
    windows = [(0, len(text))]
    if template is not None and len(template) < len(text):
        lcp = len(os.path.commonprefix([text, template]))
        lcs = len(os.path.commonprefix([text[::-1], template[::-1]]))
        windows.insert(0, (max(0, len(template) - lcs), lcp))
    for lo, hi in windows:
        for hay, needle, shift in (
            (text, prompt, 0),
            (text, stripped, lead),
            (text.lower(), prompt.lower(), 0),
            (text.lower(), stripped.lower(), lead),
        ):
            if needle and 0 <= (at := hay.find(needle, lo)) <= hi:
                return at, len(needle), shift
    return None


def piece_offsets(pieces: Sequence[str], prompt: str, template: str | None = None) -> list[Offset] | None:
    """Per token: the ``(start, end)`` span of ``prompt`` it covers, ``None`` for template tokens. Returns
    ``None`` when the prompt cannot be found in the decoded text."""
    hit = _find("".join(pieces), prompt, template)
    if hit is None:
        return None
    start, length, shift = hit
    out: list[Offset] = []
    at = 0
    for piece in pieces:
        lo, hi = max(at, start), min(at + len(piece), start + length)
        out.append((lo - start + shift, hi - start + shift) if hi > lo else None)
        at += len(piece)
    return out


def context_offsets(offsets: Sequence[Offset], n_text: int) -> list[Offset]:
    """Line the token sequence up with the ``n_text`` text tokens the image model received, by their ends:
    hosts drop a template prefix from the front and put reference-image tokens ahead of the prompt."""
    offsets = list(offsets)
    if len(offsets) >= n_text:
        return offsets[len(offsets) - n_text :]
    return [None] * (n_text - len(offsets)) + offsets


def word_positions(prompt: str, offsets: Sequence[Offset], words: Sequence[str]) -> tuple[dict[str, list[int]], list[str]]:
    found: dict[str, list[int]] = {}
    missing: list[str] = []
    for word in words:
        try:
            found.update(word_token_positions(prompt, offsets, [word]))
        except WordNotFound:
            missing.append(word)
    return found, missing
