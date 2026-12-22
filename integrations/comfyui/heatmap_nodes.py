from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .ditdaam.align import word_positions
from .ditdaam.comfy_hook import patch_model, prompt_offsets
from .ditdaam.live import LiveCapture, parse_blocks
from .ditdaam.mapfile import SUFFIX, list_saved, load_maps, save_maps
from .ditdaam.sheet import check_image, draw_matches, pick_words, word_maps
from .ditdaam.spot import cell_at, prompt_words, ranked_text, spot_sheet, words_at

log = logging.getLogger("dit-daam")
NO_FILES = "(no saved maps yet)"


def _to_pil(image: torch.Tensor) -> Image.Image:
    return Image.fromarray((image.detach().cpu().float().clamp(0, 1).numpy() * 255).round().astype(np.uint8))


def _to_tensor(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)


def _output_dir() -> Path:
    import folder_paths

    return Path(folder_paths.get_output_directory())


_listing: dict[str, tuple[float, list[str]]] = {}


def _saved_list() -> list[str]:
    """ComfyUI queries each picker on page load and prompt validation. Share one directory scan."""
    root = str(_output_dir())
    now = time.monotonic()
    hit = _listing.get(root)
    if hit is None or now - hit[0] > 1.0:
        hit = _listing[root] = (now, list_saved(root) or [NO_FILES])
    return list(hit[1])


def forget_saved_list() -> None:
    _listing.clear()


def _outputs(sheet, overlays, masks, picture):
    if not overlays:
        img = _to_tensor(picture)[None]
        return (img, img, torch.zeros(1, img.shape[1], img.shape[2]))
    return (_to_tensor(sheet)[None], torch.stack([_to_tensor(o) for o in overlays]), masks)


class DitDaamCapture:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "blocks": ("STRING", {"default": "all", "tooltip": "all, or block numbers like 1-5,23-26"}),
                "every_nth_step": ("INT", {"default": 1, "min": 1, "max": 100, "tooltip": "2 = every second step, half the cost"}),
            }
        }

    RETURN_TYPES = ("MODEL", "DITDAAM_CAPTURE")
    RETURN_NAMES = ("model", "capture")
    FUNCTION = "patch"
    CATEGORY = "dit-daam"

    def patch(self, model, enabled, blocks, every_nth_step):
        live = LiveCapture(blocks=parse_blocks(blocks), every=every_nth_step)
        if not enabled:
            live.enabled = False
            return (model, live)
        return (patch_model(model, live), live)


class DitDaamHeatmap:
    """Use the exact positive prompt that the sampler encoded."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "capture": ("DITDAAM_CAPTURE",),
                "image": ("IMAGE",),
                "clip": ("CLIP",),
                "text": ("STRING", {"multiline": True, "default": ""}),
                "words": ("STRING", {"default": "", "tooltip": "comma separated; empty = first words of the prompt"}),
                "max_words": ("INT", {"default": 8, "min": 1, "max": 64}),
                "smooth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.5}),
                "opacity": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05}),
                "run": ("INT", {"default": -1, "min": -8, "max": 10000, "tooltip": "-1 = the newest sampling pass that fits the picture, -2 = the pass before the newest"}),
            },
            "optional": {
                "save_maps": ("BOOLEAN", {"default": False, "tooltip": "Store the full prompt, image and maps in the shared output folder"}),
                "filename_prefix": ("STRING", {"default": "dit-daam/maps"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("sheet", "overlays", "masks")
    FUNCTION = "render"
    CATEGORY = "dit-daam"
    OUTPUT_NODE = True

    def render(self, capture, image, clip, text, words="", max_words=8, smooth=1.0, opacity=0.6, run=-1,
               save_maps=False, filename_prefix="dit-daam/maps"):
        for problem in capture.problems:
            log.warning("dit-daam: %s", problem)
        height, width = image.shape[1], image.shape[2]
        requested = pick_words(text, words, max_words)
        check_image((width, height), image.shape[0] * max(1, len(requested)))
        sheets, overlays, masks = [], [], []
        matches_by_length = {}
        for i in range(image.shape[0]):
            rec = self._record(capture, i, run, width, height)
            if rec is None:
                continue
            if rec.text_len not in matches_by_length:
                offsets = prompt_offsets(
                    clip.tokenize(text), clip.tokenizer, text, rec.text_len, clip.tokenize("")
                )
                matches_by_length[rec.text_len] = (offsets, word_positions(text, offsets, requested) if offsets is not None else None)
            offsets, matches = matches_by_length[rec.text_len]
            if offsets is None:
                log.warning("dit-daam: the text was not found in the tokens; is it the prompt the sampler used?")
                continue
            picture = _to_pil(image[i])
            maps = rec.maps()
            if save_maps is True:
                self._save(rec, maps, offsets, text, picture, filename_prefix)
            sheet, ovs, msk = draw_matches(picture, maps, rec.grid, *matches, smooth, opacity)
            if ovs:
                sheets.append(_to_tensor(sheet))
                overlays.extend(_to_tensor(o) for o in ovs)
                masks.append(msk)
        if not sheets:
            return (image, image, torch.zeros(image.shape[0], height, width))
        return (torch.stack(sheets), torch.stack(overlays), torch.cat(masks))

    @staticmethod
    def _record(capture, image, run, width, height):
        if run != -1:
            return capture.last(image=image, run=run)
        rec = capture.for_picture((width, height), image)
        if rec is None and capture.last(image=image) is not None:
            log.warning("dit-daam: no sampling pass matches %dx%d. Use the original decoded image or select a pass.", width, height)
        elif rec is not None and rec.run != capture.run:
            log.info("dit-daam: drawing sampling run %d, the newest one that fits this picture", rec.run)
        return rec

    @staticmethod
    def _save(rec, maps, offsets, text, picture, filename_prefix):
        import folder_paths

        try:
            folder, name, counter, _, _ = folder_paths.get_save_image_path(
                filename_prefix, str(_output_dir()), picture.width, picture.height)
            path = save_maps(Path(folder) / f"{name}_{counter:05}_{SUFFIX}", maps, rec.grid, offsets, text,
                             image=picture, meta={"blocks": sorted(rec.blocks), "steps": sorted(rec.steps),
                                                  "count": rec.count, "host": "comfyui"})
            forget_saved_list()
            log.info("dit-daam: saved maps to %s", path)
        except Exception as exc:  # noqa: BLE001 - the sheet still gets drawn
            log.warning("dit-daam: maps not saved: %s: %s", type(exc).__name__, exc)


def _saved_file(file):
    root = _output_dir().resolve()
    path = (root / file).resolve()
    if not path.name.endswith(SUFFIX) or root not in path.parents or not path.is_file():
        raise ValueError(f"no saved maps at {file!r} in the output folder")
    return load_maps(path)


class DitDaamHeatmapFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": (_saved_list(), {"tooltip": "saved maps in the output folder, newest first"}),
                "words": ("STRING", {"default": "", "tooltip": "comma separated; empty = first words of the prompt"}),
                "max_words": ("INT", {"default": 8, "min": 1, "max": 64}),
                "smooth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.5}),
                "opacity": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("sheet", "overlays", "masks")
    FUNCTION = "render"
    CATEGORY = "dit-daam"

    def render(self, file, words="", max_words=8, smooth=1.0, opacity=0.6):
        saved = _saved_file(file)
        sheet, overlays, masks = saved.draw(words, max_words, smooth, opacity)
        if not overlays:
            log.warning("dit-daam: none of the words %r is in the saved prompt", words)
        return _outputs(sheet, overlays, masks, saved.image)


class DitDaamHeatmapSpot:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": (_saved_list(), {"tooltip": "saved maps in the output folder, newest first"}),
                "x": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "pixel column in the saved picture"}),
                "y": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "pixel row in the saved picture"}),
                "top": ("INT", {"default": 6, "min": 1, "max": 32, "tooltip": "heatmaps of this many top words"}),
                "smooth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.5}),
                "opacity": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("sheet", "words")
    FUNCTION = "render"
    CATEGORY = "dit-daam"

    def render(self, file, x=0, y=0, top=6, smooth=1.0, opacity=0.6):
        saved = _saved_file(file)
        if saved.image is None:
            raise ValueError(f"{file} holds no picture")
        grids = word_maps(saved.maps, saved.grid, prompt_words(saved.prompt, saved.offsets), smooth)
        ranked = words_at(grids, cell_at(x, y, saved.image.size, saved.grid))
        sheet, _ = spot_sheet(saved.image, grids, (x, y), top=top, alpha=opacity, ranked=ranked)
        return (_to_tensor(sheet)[None], ranked_text(ranked))


NODE_CLASS_MAPPINGS = {"DitDaamCapture": DitDaamCapture, "DitDaamHeatmap": DitDaamHeatmap,
                       "DitDaamHeatmapFile": DitDaamHeatmapFile, "DitDaamHeatmapSpot": DitDaamHeatmapSpot}
NODE_DISPLAY_NAME_MAPPINGS = {"DitDaamCapture": "Attention Heatmap Capture", "DitDaamHeatmap": "Attention Heatmap",
                              "DitDaamHeatmapFile": "Attention Heatmap from File",
                              "DitDaamHeatmapSpot": "Attention Heatmap at Spot"}
