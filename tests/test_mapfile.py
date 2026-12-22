"""Saved maps: every prompt token's map in one file, drawable later for any word without a new render."""

import os
import time

import numpy as np
import pytest
import torch
from PIL import Image

from ditdaam.mapfile import SUFFIX, list_saved, load_maps, save_maps
from ditdaam.sheet import draw

PROMPT = "a dog in a red hat"
# one token per word, as character spans of PROMPT; a trailing template token without a span
OFFSETS = [(0, 1), (2, 5), (6, 8), (9, 10), (11, 14), (15, 18), None]
GRID = (4, 6)


def maps_for(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(len(OFFSETS), GRID[0] * GRID[1], generator=g), 0)


def picture():
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (48, 72, 3), dtype=np.uint8))


def test_round_trip_keeps_maps_prompt_offsets_and_picture(tmp_path):
    maps = maps_for()
    path = save_maps(tmp_path / f"m_00001_{SUFFIX}", maps, GRID, OFFSETS, PROMPT, image=picture(),
                     meta={"blocks": [1, 2], "steps": [0, 1, 2], "count": 6})
    saved = load_maps(path)
    assert saved.maps.dtype == torch.float32 and saved.maps.shape == maps.shape
    assert torch.allclose(saved.maps, maps, atol=1e-3, rtol=1e-2)  # stored as float16
    assert saved.grid == GRID and saved.prompt == PROMPT
    assert saved.offsets == OFFSETS
    assert np.array_equal(np.asarray(saved.image), np.asarray(picture()))
    assert saved.meta["blocks"] == [1, 2] and saved.meta["count"] == 6


def test_file_needs_no_pickle_to_open(tmp_path):
    path = save_maps(tmp_path / f"m{SUFFIX}", maps_for(), GRID, OFFSETS, PROMPT, image=picture())
    with np.load(path, allow_pickle=False) as data:
        assert {"maps", "meta"} <= set(data.files)


def test_picture_is_optional(tmp_path):
    saved = load_maps(save_maps(tmp_path / f"m{SUFFIX}", maps_for(), GRID, OFFSETS, PROMPT))
    assert saved.image is None


def test_other_npz_files_are_refused(tmp_path):
    np.savez(tmp_path / "other.npz", maps=np.zeros(3))
    with pytest.raises(ValueError, match="not a dit-daam"):
        load_maps(tmp_path / "other.npz")


def test_any_word_drawn_from_the_file_matches_drawing_from_the_live_maps(tmp_path):
    maps, image = maps_for(3), picture()
    saved = load_maps(save_maps(tmp_path / f"m{SUFFIX}", maps, GRID, OFFSETS, PROMPT, image=image))
    live = draw(image, maps, GRID, PROMPT, OFFSETS, ["dog", "red hat"])
    later = saved.draw(["dog", "red hat"])
    assert later[2].shape == live[2].shape == (2, 48, 72)
    assert torch.allclose(later[2], live[2], atol=2e-2)


def test_draw_from_file_without_a_stored_picture_needs_one(tmp_path):
    saved = load_maps(save_maps(tmp_path / f"m{SUFFIX}", maps_for(), GRID, OFFSETS, PROMPT))
    with pytest.raises(ValueError, match="picture"):
        saved.draw(["dog"])
    assert saved.draw(["dog"], image=picture())[2].shape == (1, 48, 72)


def test_list_saved_finds_only_map_files_newest_first(tmp_path):
    (tmp_path / "sub").mkdir()
    old = save_maps(tmp_path / f"a_00001_{SUFFIX}", maps_for(), GRID, OFFSETS, PROMPT)
    save_maps(tmp_path / "sub" / f"b_00001_{SUFFIX}", maps_for(), GRID, OFFSETS, PROMPT)
    picture().save(tmp_path / "a_00001_.png")
    np.savez(tmp_path / "other.npz", x=np.zeros(1))
    now = time.time()
    os.utime(old, (now - 100, now - 100))
    assert list_saved(tmp_path) == [f"sub/b_00001_{SUFFIX}", f"a_00001_{SUFFIX}"]
    assert list_saved(tmp_path / "missing") == []


def test_draw_names_words_missing_from_the_prompt():
    sheet, overlays, masks = draw(picture(), maps_for(), GRID, PROMPT, OFFSETS, ["dog", "cat"])
    assert len(overlays) == 1 and masks.shape[0] == 1
    assert sheet.size[0] > 2 * 48  # image, dog, and the "not found" panel
