import torch
from PIL import Image

from ditdaam.trace import Trace


def test_trace_roundtrip(tmp_path):
    t = Trace(
        model="krea2-turbo",
        prompt="a dog wearing a red hat",
        image=Image.new("RGB", (32, 32), (1, 2, 3)),
        token_offsets=[(0, 1), (1, 5), None],
        token_strings=["a", " dog", "<|im_end|>"],
        token_positions=[0, 1],
        steps=[0, 1],
        layers=[0, 5],
        maps=torch.rand(2, 2, 2, 16),
        grid=(4, 4),
        meta={"seed": 7, "sigmas": [1.0, 0.5]},
    )
    t.save(tmp_path)
    back = Trace.load(tmp_path)
    assert back.prompt == t.prompt and back.grid == (4, 4) and back.meta["seed"] == 7
    assert back.steps == [0, 1] and back.layers == [0, 5]
    torch.testing.assert_close(back.maps, t.maps.half().float())
    assert back.image.size == (32, 32)
    assert back.word_indices(["dog"]) == {"dog": [1]}


def test_default_variant_shares_storage_on_disk_and_after_loading_legacy_files(tmp_path):
    maps = torch.rand(1, 1, 1, 4)
    trace = Trace("m", "dog", Image.new("RGB", (32, 32)), [(0, 3)], ["dog"], [0], [0], [0],
                  maps, (2, 2), {"variant": "all-mean"}, {"all-mean": maps, "text-mean": maps + 1})
    trace.save(tmp_path)
    path = tmp_path / "trace.pt"
    data = torch.load(path, weights_only=True)
    assert data["maps"] is data["variants"]["all-mean"]
    for old_format in (False, True):
        if old_format:
            data["maps"] = data["maps"].clone()
            torch.save(data, path)
        loaded = Trace.load(tmp_path)
        assert loaded.maps is loaded.variants["all-mean"]
        assert not torch.equal(loaded.maps, loaded.variants["text-mean"])
    loaded.use("text-mean").save(tmp_path)
    back = Trace.load(tmp_path)
    assert back.maps is back.variants["text-mean"]
