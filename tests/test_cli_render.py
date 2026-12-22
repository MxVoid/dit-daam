import torch
from PIL import Image

from ditdaam.cli import main, parse_ranges
from ditdaam.render import default_words
from ditdaam.trace import Trace


def test_parse_ranges():
    assert parse_ranges("0-3,7,10-11") == [0, 1, 2, 3, 7, 10, 11]
    assert parse_ranges(None) is None and parse_ranges("all") is None


def test_default_words_skip_stopwords():
    assert default_words("A dog wearing a red hat") == ["dog", "red", "hat"]


def test_default_words_keep_words_with_digits_and_skip_bare_numbers():
    assert default_words("sks1 dog, 3 red hats, a 4k photo") == ["sks1", "dog", "red", "hats", "4k", "photo"]


def fake_trace(tmp_path):
    maps = torch.zeros(2, 3, 6, 16)
    maps[:, :, 1, :4] = 1.0  # "dog" lights the top row
    maps[:, :, 5, 12:] = 1.0  # "hat" lights the bottom row
    t = Trace(
        model="krea2-turbo", prompt="a dog wearing a red hat",
        image=Image.new("RGB", (64, 64), (90, 120, 150)),
        token_offsets=[(0, 1), (1, 5), (5, 13), (13, 15), (15, 19), (19, 23), None],
        token_strings=["a", " dog", " wearing", " a", " red", " hat", "<|im_end|>"],
        token_positions=[0, 1, 2, 3, 4, 5], steps=[0, 1], layers=[0, 1, 2],
        maps=maps, grid=(4, 4), meta={"sigmas": [1.0, 0.5]},
    )
    t.save(tmp_path / "tr")
    return tmp_path / "tr"


def test_render_command_writes_overlays_and_sweeps(tmp_path):
    tr = fake_trace(tmp_path)
    assert main(["render", str(tr), "--words", "dog", "hat", "--layers", "1-2", "--use-steps", "1"]) == 0
    out = tr / "overlays"
    names = {p.name for p in out.iterdir()}
    assert {"dog.png", "hat.png", "sheet.png", "dog_by_layer.png", "dog_by_step.png"} <= names
    dog = Image.open(out / "dog.png").convert("L")
    # top of the image is hotter (brighter colormap) than the bottom for "dog"
    assert dog.getpixel((32, 4)) > dog.getpixel((32, 60))


def test_tokens_command(tmp_path, capsys):
    tr = fake_trace(tmp_path)
    assert main(["tokens", str(tr)]) == 0
    assert "' dog'" in capsys.readouterr().out


def test_invalid_ranges_are_rejected_before_loading_weights_or_writing_images(tmp_path):
    import pytest

    from ditdaam.cli import build_parser

    for flag in ("--capture-layers", "--capture-steps", "--layers", "--use-steps"):
        for value in ("5-1", "1,3-2", ",", "bad", "-2"):
            with pytest.raises(SystemExit):
                build_parser().parse_args(["run", "--weights", ".", "--prompt", "dog", "--out", ".", flag, value])
    tr = fake_trace(tmp_path)
    with pytest.raises(SystemExit, match="9"):
        main(["render", str(tr), "--layers", "9"])
    assert not (tr / "overlays").exists()


def test_render_reserves_sheet_and_sweep_names(tmp_path):
    from ditdaam.render import render

    tr = Trace.load(fake_trace(tmp_path))
    tr.prompt = "sheet dog dog_by_layer"
    tr.token_offsets = [(0, 5), (6, 9), (10, 22)]
    paths = render(tr, ["sheet", "dog", "dog_by_layer"], tmp_path / "out")
    assert len(set(paths)) == len(paths) == 10
    assert Image.open(tmp_path / "out" / "sheet.png").width > 64


def test_run_checks_selections_before_loading_the_model(monkeypatch):
    import pytest

    from ditdaam import run

    def unexpected_load(*args, **kwargs):
        pytest.fail("invalid selection reached model loading")

    monkeypatch.setattr(run, "run_krea2", unexpected_load)
    for flags in (["--capture-layers", "28"], ["--capture-steps", "8"],
                  ["--capture-steps", "2-3", "--use-steps", "0"]):
        with pytest.raises(SystemExit):
            main(["run", "--weights", ".", "--prompt", "dog", "--out", ".", *flags])


def test_spot_like_word_names_are_distinct():
    from ditdaam.render import output_names

    names = output_names(["at_1", "At_1", "at_1_2"])
    assert len({value.casefold() for value in names.values()}) == 3
    assert "at_1_2" not in {value.casefold() for value in names.values()}
