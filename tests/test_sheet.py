import torch
from PIL import Image

from ditdaam.sheet import pick_words, render_sheet, word_maps

PROMPT = "A dog wearing a red hat, sitting next to a red-brick wall in the garden at night"


def test_pick_words_accepts_strings_lists_and_empty():
    assert pick_words(PROMPT, "dog, red hat\nwall") == ["dog", "red hat", "wall"]
    assert pick_words(PROMPT, ["dog", " hat "]) == ["dog", "hat"]
    auto = pick_words(PROMPT, "", max_words=3)
    assert auto == ["dog", "red", "hat"]
    assert len(pick_words(PROMPT, None)) == 8


def test_word_maps_sum_a_words_tokens_on_the_grid():
    maps = torch.zeros(4, 6)  # 4 text tokens, 2x3 image grid
    maps[1, 0], maps[2, 5] = 1.0, 2.0
    out = word_maps(maps, (2, 3), {"dog": [1, 2], "hat": [3]}, smooth=0)
    assert out["dog"].shape == (2, 3)
    assert out["dog"][0, 0] == 1.0 and out["dog"][1, 2] == 2.0 and float(out["hat"].sum()) == 0.0


def test_render_sheet_panels_overlays_and_masks():
    image = Image.new("RGB", (96, 64), (10, 120, 200))
    hot = torch.zeros(4, 6)
    hot[0, 0] = 1.0  # top-left cell
    sheet, overlays, masks = render_sheet(image, {"dog": hot, "hat": hot.flip(0, 1)}, panel=48)
    assert len(overlays) == 2 and overlays[0].size == image.size
    assert masks.shape == (2, 64, 96) and float(masks.min()) >= 0 and float(masks.max()) <= 1
    y, x = divmod(int(masks[0].argmax()), 96)
    assert y < 16 and x < 16
    y, x = divmod(int(masks[1].argmax()), 96)
    assert y >= 48 and x >= 80
    assert sheet.size[0] == 3 * 48  # image + two words in one row


def test_render_sheet_names_missing_words_without_failing():
    image = Image.new("RGB", (96, 64))
    sheet, overlays, _ = render_sheet(image, {"dog": torch.rand(4, 6)}, missing=["cat"], panel=48)
    assert len(overlays) == 1 and sheet.size[0] == 3 * 48  # image, dog, note panel


def test_render_sheet_with_no_words_returns_the_image():
    image = Image.new("RGB", (96, 64), (1, 2, 3))
    sheet, overlays, masks = render_sheet(image, {})
    assert sheet.size == image.size and overlays == [] and masks.shape == (0, 64, 96)


def test_overlay_and_mask_share_one_resize_per_word(monkeypatch):
    from unittest.mock import Mock

    from torch.nn import functional

    resize = Mock(wraps=functional.interpolate)
    monkeypatch.setattr(functional, "interpolate", resize)
    image = Image.new("RGB", (96, 64))
    render_sheet(image, {"dog": torch.rand(4, 6), "hat": torch.rand(4, 6)})
    assert resize.call_count == 2
