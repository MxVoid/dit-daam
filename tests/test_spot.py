"""Click a spot: which prompt words did this part of the picture look at."""

import numpy as np
import pytest
import torch
from PIL import Image

from ditdaam.sheet import word_maps
from ditdaam.spot import (
    cell_at,
    mark_spot,
    prompt_words,
    spot_pixel,
    spot_sheet,
    words_at,
)

PROMPT = "a dog in a red hat"
OFFSETS = [(0, 1), (2, 5), (6, 8), (9, 10), (11, 14), (15, 18), None]
GRID = (4, 6)


def test_cell_at_maps_pixels_to_grid_cells_and_clamps():
    assert cell_at(0, 0, (72, 48), GRID) == (0, 0)
    assert cell_at(71, 47, (72, 48), GRID) == (3, 5)
    assert cell_at(13, 13, (72, 48), GRID) == (1, 1)  # 12 px per cell
    assert cell_at(-5, 500, (72, 48), GRID) == (3, 0)


def test_prompt_words_skip_stopwords_and_template_tokens():
    words = prompt_words(PROMPT, OFFSETS)
    assert list(words) == ["dog", "red", "hat"]
    assert words["hat"] == [5]


def test_word_concentrated_at_the_spot_ranks_first():
    maps = torch.full((len(OFFSETS), GRID[0] * GRID[1]), 0.1)
    maps[5, 1 * 6 + 2] = 0.6  # "hat" is read mostly at row 1, col 2
    grids = word_maps(maps, GRID, prompt_words(PROMPT, OFFSETS), smooth=0)
    ranked = words_at(grids, (1, 2))
    assert ranked[0][0] == "hat" and ranked[0][1] == pytest.approx(0.6 / ((0.1 * 23 + 0.6) / 24))
    flat = {w: lift for w, lift, _ in ranked}
    assert flat["dog"] == pytest.approx(1.0) and flat["red"] == pytest.approx(1.0)


def test_share_is_the_words_part_of_the_spots_attention():
    maps = torch.full((len(OFFSETS), GRID[0] * GRID[1]), 0.1)
    maps[5, 0] = 0.4
    grids = word_maps(maps, GRID, prompt_words(PROMPT, OFFSETS), smooth=0)
    share = {w: s for w, _, s in words_at(grids, (0, 0))}
    assert share["hat"] == pytest.approx(0.4) and share["dog"] == pytest.approx(0.1)


def _picture():
    return Image.fromarray(np.full((48, 72, 3), 40, dtype=np.uint8))


def _hat_grids():
    maps = torch.full((len(OFFSETS), GRID[0] * GRID[1]), 0.1)
    maps[5, 1 * 6 + 2] = 0.6
    return word_maps(maps, GRID, prompt_words(PROMPT, OFFSETS), smooth=0)


def test_mark_spot_draws_a_ring_around_the_pixel_only():
    marked = np.asarray(mark_spot(_picture(), (30, 15))).astype(int)
    ring = np.abs(marked - 40).sum(-1) > 0
    assert ring[15, 30 - 6 : 30 + 7].any() and not ring[15, 30]  # a ring, the spot itself left visible
    assert not ring[40, 5] and not ring[2, 70]


def test_spot_sheet_shows_the_marked_picture_then_the_top_words():
    sheet, ranked = spot_sheet(_picture(), _hat_grids(), (30, 15), top=2)
    assert len(ranked) == 2 and ranked[0][0] == "hat"
    alone, none = spot_sheet(_picture(), _hat_grids(), (30, 15), top=0)
    assert none == [] and alone.size[0] < sheet.size[0]


def test_a_faint_sharp_word_does_not_outrank_the_word_that_fills_the_spot():
    maps = torch.full((len(OFFSETS), GRID[0] * GRID[1]), 0.1)
    maps[1] = 0.0
    maps[1, 1 * 6 + 2] = 0.001  # "dog": almost nothing, all of it at the spot (lift 24)
    maps[5, 1 * 6 + 2] = 0.3  # "hat": most of the spot's attention (lift ~2.8)
    ranked = words_at(word_maps(maps, GRID, prompt_words(PROMPT, OFFSETS), smooth=0), (1, 2))
    assert [w for w, _, _ in ranked] == ["hat", "dog", "red"]


def test_spot_pixel_refuses_points_outside_the_picture():
    assert spot_pixel(71.9, 47.0, (72, 48)) == (71, 47)
    for x, y in [(72, 10), (10, 48), (-1, 5), (float("nan"), 5), (5, float("inf"))]:
        with pytest.raises(ValueError, match="outside the 72x48 picture"):
            spot_pixel(x, y, (72, 48))
    with pytest.raises(ValueError, match="outside"):
        spot_sheet(_picture(), _hat_grids(), (500, 15))


def test_spot_ring_stays_visible_on_a_yellow_picture():
    yellow = np.array([250, 220, 40])
    picture = Image.fromarray(np.broadcast_to(yellow, (1024, 1536, 3)).astype(np.uint8))
    sheet, _ = spot_sheet(picture, _hat_grids(), (768, 512), top=0)  # one 384x256 panel, spot at (192, 128)
    arr = np.asarray(sheet).astype(int)
    rows = [r for r in range(arr.shape[0]) if np.abs(arr[r, 5] - yellow).sum() < 30]
    dark = (arr[rows][:, 150:235].sum(-1) < 150).sum()
    assert dark >= 40


def test_spot_sheet_never_drops_words_from_the_end_of_the_ranking():
    _, ranked = spot_sheet(_picture(), _hat_grids(), (30, 15), top=-1)
    assert ranked == []
