"""Keep one averaged float16 map per token so words can be selected after sampling."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import torch
from PIL import Image

from .sheet import check_image, draw

SUFFIX = ".ditdaam.npz"
FORMAT = "dit-daam maps"
VERSION = 1
MAX_VALUES = 64 * 1024 * 1024
LIMITS = {"meta.npy": 4 << 20, "maps.npy": MAX_VALUES * 2, "image_png.npy": 64 << 20}


def _check_grid(shape, grid, offsets, prompt):
    if (len(shape) != 2 or not 1 <= shape[0] <= 8192 or not 1 <= shape[1] <= 65536
            or math.prod(shape) > MAX_VALUES):
        raise ValueError("map dimensions exceed the supported limits")
    if (not isinstance(grid, (list, tuple)) or len(grid) != 2
            or any(type(n) is not int or n <= 0 for n in grid) or math.prod(grid) != shape[1]):
        raise ValueError("map grid does not match its columns")
    if not isinstance(prompt, str) or len(prompt) > 65536:
        raise ValueError("invalid or oversized prompt")
    if not isinstance(offsets, list) or len(offsets) != shape[0]:
        raise ValueError("expected one token offset per map row")
    for o in offsets:
        if o is not None and not (isinstance(o, list) and len(o) == 2 and all(type(i) is int for i in o)
                                  and 0 <= o[0] <= o[1] <= len(prompt)):
            raise ValueError("invalid token offset")


@dataclass
class SavedMaps:
    maps: torch.Tensor  # float32 [n_text, n_image]
    grid: tuple[int, int]
    offsets: list
    prompt: str
    image: Image.Image | None = None
    meta: dict = field(default_factory=dict)

    def draw(self, words, max_words: int = 8, smooth: float = 1.0, alpha: float = 0.6, image: Image.Image | None = None):
        picture = image if image is not None else self.image
        if picture is None:
            raise ValueError("this file holds no picture: pass the one it was made from")
        return draw(picture, self.maps, self.grid, self.prompt, self.offsets, words, max_words, smooth, alpha)


def save_maps(path, maps: torch.Tensor, grid, offsets, prompt: str, image: Image.Image | None = None,
              meta: dict | None = None) -> Path:
    """Close the temporary file before replacing the destination on Windows."""
    path = Path(path)
    info = dict(meta or {})
    info.update(format=FORMAT, version=VERSION, prompt=prompt, grid=[int(g) for g in grid],
                offsets=[None if o is None else [int(o[0]), int(o[1])] for o in offsets])
    _check_grid(maps.shape, info["grid"], info["offsets"], prompt)
    metadata = np.array(json.dumps(info))
    if metadata.nbytes > LIMITS["meta.npy"]:
        raise ValueError("map metadata is too large")
    arrays = {"maps": maps.detach().to(device="cpu", dtype=torch.float16).numpy(), "meta": metadata}
    if image is not None:
        check_image(image.size)
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        arrays["image_png"] = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
            np.savez_compressed(tmp, **arrays)
        os.replace(temp_path, path)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return path


def _read_array(z, name, info=None):
    entry = z.getinfo(name)
    if entry.file_size > LIMITS[name] + 4096 or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ValueError(f"unsupported or oversized {name}")
    with z.open(entry) as f:
        # The NPY header can claim a larger allocation than the entire ZIP member.
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("unsupported array header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f, max_header_size=1024)
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("invalid array dimensions")
        size = math.prod(shape) * dtype.itemsize
        if not 0 < size <= LIMITS[name] or f.tell() + size != entry.file_size:
            raise ValueError(f"invalid byte count for {name}")
        if name == "maps.npy":
            _check_grid(shape, info.get("grid"), info.get("offsets"), info.get("prompt"))
            valid = dtype.kind == "f" and dtype.itemsize == 2
        elif name == "meta.npy":
            valid = not shape and dtype.kind == "U"
        else:
            valid = len(shape) == 1 and dtype == np.uint8
        if not valid:
            raise ValueError(f"invalid type or dimensions for {name}")
        return np.frombuffer(f.read(size), dtype=dtype).reshape(shape, order="F" if fortran else "C")


def _check_directory(file):
    # ZipFile indexes every member eagerly. Our writer emits 2 or 3 entries,
    # no ZIP64 directory and no archive comment.
    size = os.fstat(file.fileno()).st_size
    if not 22 <= size <= 200 << 20:
        raise ValueError("invalid map archive size")
    file.seek(-22, os.SEEK_END)
    end = file.read(22)
    if len(end) != 22 or end[:4] != b"PK\x05\x06":
        raise ValueError("invalid map archive")
    count, length, start, comment = struct.unpack_from("<HIIH", end, 10)
    if count not in (2, 3) or length > 4096 or start + length + 22 != size or comment:
        raise ValueError("not a dit-daam maps file")
    file.seek(-42, os.SEEK_END)
    if file.read(4) == b"PK\x06\x07":
        raise ValueError("unsupported map directory")
    file.seek(0)


def load_maps(path) -> SavedMaps:
    try:
        with open(path, "rb") as file:
            _check_directory(file)
            with ZipFile(file) as z:
                names = z.namelist()
                if (len(names) != len(set(names)) or not {"meta.npy", "maps.npy"} <= set(names) <= LIMITS.keys()):
                    raise ValueError(f"{path} is not a dit-daam maps file")
                info = json.loads(_read_array(z, "meta.npy").item())
                if not isinstance(info, dict) or info.get("format") != FORMAT or info.get("version") != VERSION:
                    raise ValueError("unsupported dit-daam map format or version")
                maps = torch.from_numpy(_read_array(z, "maps.npy", info).astype(np.float32))
                image = None
                if "image_png.npy" in names:
                    with Image.open(io.BytesIO(_read_array(z, "image_png.npy")), formats=["PNG"]) as picture:
                        check_image(picture.size)
                        image = picture.convert("RGB")
    except (BadZipFile, EOFError, RecursionError, Image.DecompressionBombError) as exc:
        raise ValueError("damaged or oversized map archive") from exc
    offsets = [None if o is None else tuple(o) for o in info.pop("offsets")]
    return SavedMaps(maps, tuple(info.pop("grid")), offsets, info.pop("prompt"), image, info)


def list_saved(root) -> list[str]:
    """Map files under ``root`` as ``/``-separated relative paths, newest first."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = [p for p in root.rglob(f"*{SUFFIX}") if p.is_file()]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.relative_to(root).as_posix() for p in found]
