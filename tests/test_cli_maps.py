"""`dit-daam maps FILE`: draw any words from a saved maps file, or list the prompt's tokens."""

import numpy as np
import pytest
import torch
from PIL import Image

from ditdaam.cli import main
from ditdaam.mapfile import SUFFIX, save_maps

PROMPT = "a dog in a red hat"
OFFSETS = [(0, 1), (2, 5), (6, 8), (9, 10), (11, 14), (15, 18), None]


def saved(tmp_path):
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (48, 72, 3), dtype=np.uint8))
    return save_maps(tmp_path / f"pic_00001_{SUFFIX}", torch.rand(len(OFFSETS), 24), (4, 6), OFFSETS, PROMPT, image=image)


def test_maps_writes_a_sheet_and_one_overlay_per_word(tmp_path, capsys):
    path = saved(tmp_path)
    assert main(["maps", str(path), "--words", "dog", "red hat", "--out", str(tmp_path / "out")]) == 0
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["pic_00001_dog.png", "pic_00001_red_hat.png", "pic_00001_sheet.png"]
    assert Image.open(tmp_path / "out" / "pic_00001_dog.png").size == (72, 48)


def test_maps_tokens_lists_each_token_with_its_text(tmp_path, capsys):
    assert main(["maps", str(saved(tmp_path)), "--tokens"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "7 tokens, grid 4x6"
    assert out[2].split() == ["1", "dog"] and out[7].split() == ["6", "-"]


def test_maps_at_ranks_the_words_read_at_that_pixel(tmp_path, capsys):
    maps = torch.full((len(OFFSETS), 24), 0.1)
    maps[5, 1 * 6 + 2] = 0.9  # "hat" is read at row 1, col 2: pixels x 24-35, y 12-23
    image = Image.fromarray(np.zeros((48, 72, 3), dtype=np.uint8))
    path = save_maps(tmp_path / f"pic_00001_{SUFFIX}", maps, (4, 6), OFFSETS, PROMPT, image=image)
    assert main(["maps", str(path), "--at", "30,15", "--smooth", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "pixel 30,15 = grid row 1, col 2"
    assert lines[1].split() == ["word", "lift", "share"]
    assert lines[2].split()[0] == "hat" and lines[2].split()[2] == "90.0%"
    spot = tmp_path / "pic_00001_at_30_15.png"
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"pic_00001_{SUFFIX}", spot.name]
    assert Image.open(spot).size[0] > 72  # the marked picture plus the top words' heatmaps


def _hat_file(tmp_path):
    maps = torch.full((len(OFFSETS), 24), 0.1)
    maps[5, 1 * 6 + 2] = 0.9
    image = Image.fromarray(np.zeros((48, 72, 3), dtype=np.uint8))
    return save_maps(tmp_path / f"pic_00001_{SUFFIX}", maps, (4, 6), OFFSETS, PROMPT, image=image)


@pytest.mark.parametrize("at", ["5000,5000", "72,10", "nan,5", "inf,5", "1e400,5", "30", "", "a,b"])
def test_maps_at_refuses_a_spot_that_is_not_in_the_picture(tmp_path, at):
    path = _hat_file(tmp_path)
    with pytest.raises(SystemExit, match="72x48"):
        main(["maps", str(path), "--at", at])
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_maps_at_names_the_file_after_the_pixel_it_ranked(tmp_path, capsys):
    path = _hat_file(tmp_path)
    assert main(["maps", str(path), "--at", "11.6,15"]) == 0
    assert main(["maps", str(path), "--at", "12.4,15"]) == 0
    out = capsys.readouterr().out
    assert "pixel 11,15 = grid row 1, col 0" in out and "pixel 12,15 = grid row 1, col 1" in out
    assert {p.name for p in tmp_path.iterdir()} >= {"pic_00001_at_11_15.png", "pic_00001_at_12_15.png"}


@pytest.mark.parametrize("extra", [["--words", "hat"], ["--tokens"], ["--top", "0"], ["--top", "-1"]])
def test_maps_at_refuses_options_it_would_ignore(tmp_path, extra):
    with pytest.raises(SystemExit):
        main(["maps", str(_hat_file(tmp_path)), "--at", "30,15", *extra])


def test_overlay_names_cannot_replace_sheet_or_each_other(tmp_path):
    prompt = "sheet red hat red_hat"
    path = save_maps(tmp_path / "x.ditdaam.npz", torch.rand(4, 4), (2, 2),
                     [(0, 5), (6, 9), (10, 13), (14, 21)], prompt, image=Image.new("RGB", (32, 32)))
    main(["maps", str(path), "--words", "sheet", "red hat", "red_hat"])
    assert len(list(tmp_path.glob("*.png"))) == 4
    assert Image.open(tmp_path / "x_sheet.png").width > 32
