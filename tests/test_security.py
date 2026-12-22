import argparse
import io
import json
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image

from ditdaam.cli import parse_ranges
from ditdaam.live import parse_blocks
from ditdaam.mapfile import load_maps, save_maps
from ditdaam.models.moss import load_moss_module
from ditdaam.sheet import pick_words, render_sheet
from ditdaam.trace import Trace


def test_ranges_have_allocation_limits():
    with pytest.raises(ValueError):
        parse_blocks("0-4096")


def test_cli_ranges_have_a_total_limit():
    with pytest.raises(argparse.ArgumentTypeError):
        parse_ranges("0-40000,30000-65000")


def test_explicit_words_are_bounded_separately():
    assert pick_words("", "cat,dog", 1) == ["cat", "dog"]
    with pytest.raises(ValueError):
        pick_words("", ["cat"] * 65)


def test_sheet_checks_output_budget_before_resizing(monkeypatch):
    monkeypatch.setattr("ditdaam.sheet.overlay", lambda *a, **kw: pytest.fail("started rendering"))
    with pytest.raises(ValueError):
        render_sheet(Image.new("L", (2048, 2048)), dict.fromkeys(range(33)))


def test_predictable_temp_file_untouched(tmp_path):
    old = tmp_path / "a.npz.tmp"
    old.write_bytes(b"other job")
    save_maps(tmp_path / "a.npz", torch.ones(1, 1), (1, 1), [None], "")
    assert old.read_bytes() == b"other job"


def test_failed_save_leaves_no_partial_file(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError):
        save_maps(tmp_path / "a.npz", torch.ones(1, 1), (1, 1), [None], "")
    assert not list(tmp_path.iterdir())


def archive(path, maps=None, **overrides):
    meta = {"format": "dit-daam maps", "version": 1, "offsets": [[0, 1]], "prompt": "a", "grid": [1, 1]}
    meta.update(overrides)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), maps=np.ones((1, 1), "f2") if maps is None else maps)
    return path


@pytest.mark.parametrize("overrides", [
    {"grid": [-1, 1]}, {"grid": [1, 2]}, {"offsets": []}, {"prompt": 3},
    {"offsets": [[0, 2]]}, {"maps": np.zeros((1, 1), "i4")}, {"maps": np.zeros(1, "f2")},
])
def test_bad_map_metadata(tmp_path, overrides):
    with pytest.raises(ValueError):
        load_maps(archive(tmp_path / "a.npz", **overrides))


def test_declared_shape_is_checked_before_array_load(tmp_path, monkeypatch):
    path = archive(tmp_path / "a.npz", grid=[1, 65537], maps=np.zeros((1, 65537), "f2"))
    monkeypatch.setattr(torch, "from_numpy", lambda a: pytest.fail("allocated tensor"))
    with pytest.raises(ValueError):
        load_maps(path)


def test_rejects_duplicate_member(tmp_path):
    path = archive(tmp_path / "a.npz")
    with ZipFile(path, "a") as z, pytest.warns(UserWarning):
        z.writestr("maps.npy", z.read("maps.npy"))
    with pytest.raises(ValueError):
        load_maps(path)


def test_image_dimension_limit_before_decode(tmp_path, monkeypatch):
    path = archive(tmp_path / "a.npz")
    png, member = io.BytesIO(), io.BytesIO()
    Image.new("L", (1, 16385)).save(png, format="PNG")
    np.save(member, np.frombuffer(png.getvalue(), dtype=np.uint8))
    with ZipFile(path, "a") as z:
        z.writestr("image_png.npy", member.getvalue())
    monkeypatch.setattr(Image.Image, "convert", lambda *a: pytest.fail("decoded image"))
    with pytest.raises(ValueError):
        load_maps(path)


@pytest.mark.parametrize("name", ["folder/sub", "folder\\sub", "file:stream"])
def test_trace_variant_must_be_a_label(tmp_path, name):
    maps = torch.zeros((1, 1, 1, 1))
    tr = Trace("model", "a", Image.new("RGB", (8, 8)), [(0, 1)], ["a"], [0], [0], [0], maps, (1, 1),
               variants={name: maps})
    tr.save(tmp_path)
    with pytest.raises(ValueError, match="variant"):
        Trace.load(tmp_path)


def test_moss_runs_only_the_verified_bytes(monkeypatch):
    monkeypatch.delitem(sys.modules, "ditdaam_moss_pipeline", raising=False)
    monkeypatch.setattr(SourceFileLoader, "get_code", lambda *a: pytest.fail("reopened source or bytecode"))
    assert load_moss_module(Path(__file__).parent / "fixtures/pipeline_moss_image.py").MOSSImageTransformer


def test_score_rejects_redirected_output_before_loading_model(tmp_path, monkeypatch):
    from ditdaam import evaluate
    from ditdaam.cli import main

    tr = tmp_path / "tr"
    Trace("model", "dog", Image.new("RGB", (8, 8)), [(0, 3)], ["dog"], [0], [0], [0],
          torch.ones(1, 1, 1, 1), (1, 1)).save(tr)
    (tr / "score").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(evaluate, "clipseg_masks", lambda *a, **kw: pytest.fail("model loaded"))
    with pytest.raises(ValueError, match="score"):
        main(["score", str(tr)])


def test_directory_budget_checked_before_zip_index(tmp_path, monkeypatch):
    import ditdaam.mapfile as mf

    path = archive(tmp_path / "test.npz")
    with ZipFile(path, "a") as z:
        for i in range(100):
            z.writestr(str(i), b"")
    monkeypatch.setattr(mf, "ZipFile", lambda *a: pytest.fail("read oversized directory"))
    with pytest.raises(ValueError):
        load_maps(path)


def test_maps_accept_normal_memory_layout(tmp_path):
    data = np.asfortranarray(np.array([[1, 2], [3, 4]], dtype=np.float16))
    path = archive(tmp_path / "test.npz", grid=[1, 2], offsets=[None, None], maps=data)
    assert load_maps(path).maps.tolist() == data.tolist()


def test_failed_moss_hash_is_rejected_even_when_module_cached(tmp_path):
    load_moss_module(Path(__file__).parent / "fixtures/pipeline_moss_image.py")
    other = tmp_path / "pipeline_moss_image.py"
    other.write_text("# different source")
    with pytest.raises(RuntimeError, match="sha256"):
        load_moss_module(other)
