"""Build self-contained ComfyUI and ai-toolkit folders without changing the host import path."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "ditdaam"
CORE = ["core", "capture", "live", "tokens", "align", "heatmap", "render", "trace", "sheet", "mapfile", "spot"]
TARGETS = {
    "comfyui": ("ComfyUI-dit-daam", ROOT / "integrations" / "comfyui", CORE + ["comfy_hook"]),
    "ai_toolkit": ("dit_daam", ROOT / "integrations" / "ai_toolkit", CORE + ["sdpa_hook", "aitk"]),
}


def build(out: str | Path, only: list[str] | None = None) -> dict[str, Path]:
    out = Path(out)
    built = {}
    for key, (name, shim, modules) in TARGETS.items():
        if only and key not in only:
            continue
        if not any(shim.glob("*.py")):
            continue
        dest = out / name
        if dest.exists():
            shutil.rmtree(dest)
        (dest / "ditdaam").mkdir(parents=True)
        for f in sorted(shim.glob("*.py")):
            shutil.copy2(f, dest / f.name)
        (dest / "ditdaam" / "__init__.py").write_text('"""Vendored copy of the light dit-daam modules."""\n')
        for m in modules:
            shutil.copy2(SRC / f"{m}.py", dest / "ditdaam" / f"{m}.py")
        built[key] = dest
    return built


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dist"))
    for key, path in build(ap.parse_args().out).items():
        print(f"{key}: {path}")
