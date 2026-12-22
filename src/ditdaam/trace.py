from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from PIL import Image

from .tokens import word_token_positions


@dataclass
class Trace:
    model: str
    prompt: str
    image: Image.Image
    token_offsets: list  # per text-block position: (start, end) in prompt, or None
    token_strings: list[str]  # per text-block position
    token_positions: list[int]  # text-block positions captured (the T axis of maps)
    steps: list[int]
    layers: list[int]
    maps: torch.Tensor  # [S, L, T, N]
    grid: tuple[int, int]
    meta: dict = field(default_factory=dict)
    variants: dict = field(default_factory=dict)  # name -> maps, all on the same image

    def use(self, variant: str) -> Trace:
        if variant not in self.variants:
            raise KeyError(f"variant {variant!r} not in {sorted(self.variants)}")
        return replace(self, maps=self.variants[variant], meta={**self.meta, "variant": variant})

    def word_indices(self, words) -> dict[str, list[int]]:
        offsets = [tuple(o) if o is not None else None for o in self.token_offsets]
        pos = word_token_positions(self.prompt, offsets, words)
        indices = {p: i for i, p in enumerate(self.token_positions)}
        missing = {w: [p for p in ps if p not in indices] for w, ps in pos.items()}
        if any(missing.values()):
            raise ValueError(f"tokens not captured: {missing}")
        return {w: [indices[p] for p in ps] for w, ps in pos.items()}

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.image.save(out / "image.png")
        maps = self.maps.half()
        torch.save(
            {
                "maps": maps,
                "steps": self.steps,
                "layers": self.layers,
                "grid": list(self.grid),
                "token_positions": self.token_positions,
                "variants": {k: maps if v is self.maps else v.half() for k, v in self.variants.items()},
            },
            out / "trace.pt",
        )
        info = {
            "model": self.model,
            "prompt": self.prompt,
            "token_offsets": [list(o) if o is not None else None for o in self.token_offsets],
            "token_strings": self.token_strings,
            "meta": self.meta,
        }
        (out / "trace.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        return out

    @classmethod
    def load(cls, out_dir: str | Path) -> Trace:
        out = Path(out_dir)
        data = torch.load(out / "trace.pt", map_location="cpu", weights_only=True)
        info = json.loads((out / "trace.json").read_text())
        primary = data["maps"]
        maps = primary.float()
        variants = {}
        for name, tensor in data.get("variants", {}).items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", name):
                raise ValueError("invalid trace variant name")
            # Older traces stored two independent copies of the default variant.
            if tensor is primary or (name == info["meta"].get("variant") and torch.equal(primary, tensor)):
                variants[name] = maps
            else:
                variants[name] = tensor.float()
        return cls(
            model=info["model"],
            prompt=info["prompt"],
            image=Image.open(out / "image.png").convert("RGB"),
            token_offsets=info["token_offsets"],
            token_strings=info["token_strings"],
            token_positions=list(data["token_positions"]),
            steps=list(data["steps"]),
            layers=list(data["layers"]),
            maps=maps,
            grid=tuple(data["grid"]),
            meta=info["meta"],
            variants=variants,
        )
