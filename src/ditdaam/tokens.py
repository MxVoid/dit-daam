from __future__ import annotations

import re
from collections.abc import Sequence

Offset = tuple[int, int] | None


class WordNotFound(ValueError):
    pass


def word_token_positions(prompt: str, offsets: Sequence[Offset], words: Sequence[str]) -> dict[str, list[int]]:
    """Include every whole-word match, counting a shared token only once."""
    spans = [(i, s, e) for i, off in enumerate(offsets) if off is not None for s, e in [off] if e > s]
    covered_until = max((e for _, _, e in spans), default=0)
    result: dict[str, list[int]] = {}
    for word in words:
        pattern = re.compile(r"(?<!\w)" + re.escape(word.strip()) + r"(?!\w)", re.IGNORECASE)
        matches = list(pattern.finditer(prompt))
        if not matches:
            raise WordNotFound(f"{word!r} does not occur in the prompt {prompt!r}")
        positions: set[int] = set()
        for m in matches:
            positions.update(i for i, s, e in spans if s < m.end() and e > m.start())
        if not positions:
            if matches[0].start() >= covered_until:
                raise WordNotFound(f"{word!r} falls after the tokenizer truncated the prompt")
            raise WordNotFound(f"no token covers {word!r}")
        result[word] = sorted(positions)
    return result
