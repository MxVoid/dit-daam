from __future__ import annotations

import json
import os
import re
from pathlib import Path

KEYS = {"transformer_file", "loras", "size", "steps", "guidance", "sampler"}


def load_recipe(path) -> dict:
    recipe = json.loads(Path(path).read_text())
    if not isinstance(recipe, dict):
        raise ValueError(f"{path}: a recipe is a JSON object")  # noqa: TRY004 - invalid file content
    unknown = sorted(set(recipe) - KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown recipe keys {unknown} (known: {sorted(KEYS)})")
    if "loras" in recipe:
        recipe["loras"] = [(str(p), float(s)) for p, s in recipe["loras"]]
    if "size" in recipe:
        w, h = recipe["size"]
        recipe["size"] = (int(w), int(h))
    return recipe


def is_absolute(path: str) -> bool:
    return os.path.isabs(path) or bool(re.match(r"^([A-Za-z]:[\\/]|\\\\)", path))


def resolve_path(path: str, root: str) -> str:
    """``path`` under ``root``, written with ``root``'s separator; absolute paths are kept."""
    if is_absolute(path) or not root:
        return path
    sep = "\\" if "\\" in root else "/"
    return root.rstrip("\\/") + sep + path.replace("\\", sep).replace("/", sep)
