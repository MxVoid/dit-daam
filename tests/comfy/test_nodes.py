"""The built custom-node folder, loaded the way ComfyUI loads it, on real ComfyUI tokenizers and sampler."""

import importlib.util
import sys
from pathlib import Path

import comfyui_version
import pytest
import tiny
import torch

ROOT = Path(__file__).parent.parent.parent
PROMPT = "A dog wearing a red hat, sitting next to a red-brick wall"
HAS_MOSS = tuple(int(x) for x in comfyui_version.__version__.split(".")[:2]) >= (0, 45)


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("build_integrations", ROOT / "scripts" / "build_integrations.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    folder = builder.build(tmp_path_factory.mktemp("dist"))["comfyui"]
    spec = importlib.util.spec_from_file_location("ditdaam_node_pack", folder / "__init__.py",
                                                  submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["ditdaam_node_pack"] = module
    spec.loader.exec_module(module)
    return module


class Clip:
    """What the heatmap node uses of ComfyUI's CLIP object."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def tokenize(self, text, **kwargs):
        return self.tokenizer.tokenize_with_weights(text, **kwargs)


def krea_clip():
    import comfy.text_encoders.krea2

    return Clip(comfy.text_encoders.krea2.Krea2Tokenizer())


def inner_tokenizer(clip, name):
    """ComfyUI keeps the Hugging Face tokenizer under `<name>` or `clip_<name>` depending on the encoder."""
    holder = getattr(clip.tokenizer, name, None) or getattr(clip.tokenizer, f"clip_{name}")
    return holder.tokenizer


def ids_of(clip, text):
    (batches,) = clip.tokenize(text).values()
    return [t[0] for b in batches for t in b]


def krea_text_len(ids):
    """As Krea2TEModel.encode_token_weights: the output starts after the second <|im_start|> + 'user' + newline."""
    second = [i for i, t in enumerate(ids) if t == 151644][1]
    return len(ids) - (second + 3)


@pytest.fixture(autouse=True)
def output_dir(tmp_path, monkeypatch):
    """Saved maps go to ComfyUI's output folder: a temporary one here."""
    import folder_paths

    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(out))
    return out


def test_node_mappings(pack):
    assert set(pack.NODE_CLASS_MAPPINGS) == {"DitDaamCapture", "DitDaamHeatmap", "DitDaamHeatmapFile", "DitDaamHeatmapSpot"}
    assert set(pack.NODE_DISPLAY_NAME_MAPPINGS) == set(pack.NODE_CLASS_MAPPINGS)
    for cls in pack.NODE_CLASS_MAPPINGS.values():
        assert hasattr(cls, cls.FUNCTION) and "required" in cls.INPUT_TYPES()


def test_krea2_words_land_on_their_tokens(pack):
    from ditdaam_node_pack.ditdaam.align import word_positions
    from ditdaam_node_pack.ditdaam.comfy_hook import prompt_offsets

    clip = krea_clip()
    ids = ids_of(clip, PROMPT)
    n_text = krea_text_len(ids)
    offsets = prompt_offsets(clip.tokenize(PROMPT), clip.tokenizer, PROMPT, n_text)
    found, missing = word_positions(PROMPT, offsets, ["dog", "red", "wall", "cat"])
    decode = inner_tokenizer(clip, "qwen3vl_4b").decode
    drop = len(ids) - n_text
    assert missing == ["cat"]
    assert decode([ids[drop + p] for p in found["dog"]]).strip() == "dog"
    assert [decode([ids[drop + p]]).strip() for p in found["red"]] == ["red", "red"]


@pytest.mark.skipif(not HAS_MOSS, reason="MOSS-Image arrived in ComfyUI 0.45")
def test_moss_words_land_on_their_tokens(pack):
    import comfy.text_encoders.moss_image
    from ditdaam_node_pack.ditdaam.align import word_positions
    from ditdaam_node_pack.ditdaam.comfy_hook import prompt_offsets

    clip = Clip(comfy.text_encoders.moss_image.MOSSImageTokenizer())
    ids = ids_of(clip, PROMPT)
    offsets = prompt_offsets(clip.tokenize(PROMPT), clip.tokenizer, PROMPT, len(ids))  # MOSS keeps every token
    found, _ = word_positions(PROMPT, offsets, ["dog", "hat"])
    decode = inner_tokenizer(clip, "qwen35_9b").decode
    assert decode([ids[p] for p in found["dog"]]).strip() == "dog"
    assert decode([ids[p] for p in found["hat"]]).strip() == "hat"


def test_capture_and_heatmap_nodes_end_to_end(pack):
    capture_node, heatmap_node = pack.NODE_CLASS_MAPPINGS["DitDaamCapture"](), pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]()
    clip = krea_clip()
    n_text = krea_text_len(ids_of(clip, PROMPT))
    model = tiny.krea2()
    patched, capture = capture_node.patch(model, True, "all", 1)
    pos = torch.randn(1, n_text, 96, generator=torch.Generator().manual_seed(1))
    neg = torch.randn(1, 4, 96, generator=torch.Generator().manual_seed(2))
    tiny.sample(patched, (1, 16, 1, 8, 8), pos, neg)
    image = torch.rand(1, 64, 64, 3)
    sheet, overlays, masks = heatmap_node.render(capture, image, clip, PROMPT, "dog, red hat, cat", 8, 1.0, 0.6, -1)
    assert overlays.shape == (2, 64, 64, 3) and masks.shape == (2, 64, 64)
    assert sheet.ndim == 4 and sheet.shape[0] == 1 and sheet.shape[-1] == 3
    assert float(overlays.min()) >= 0 and float(overlays.max()) <= 1
    auto = heatmap_node.render(capture, image, clip, PROMPT, "", 3, 1.0, 0.6, -1)
    assert auto[1].shape[0] == 3  # first three content words


def test_disabled_capture_passes_everything_through(pack):
    capture_node, heatmap_node = pack.NODE_CLASS_MAPPINGS["DitDaamCapture"](), pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]()
    model = tiny.krea2()
    patched, capture = capture_node.patch(model, False, "all", 1)
    assert patched is model
    image = torch.rand(1, 64, 64, 3)
    sheet, overlays, masks = heatmap_node.render(capture, image, krea_clip(), PROMPT, "dog", 8, 1.0, 0.6, -1)
    assert torch.equal(sheet, image) and torch.equal(overlays, image) and masks.shape == (1, 64, 64)


def sampled_capture(pack, clip):
    n_text = krea_text_len(ids_of(clip, PROMPT))
    patched, capture = pack.NODE_CLASS_MAPPINGS["DitDaamCapture"]().patch(tiny.krea2(), True, "all", 1)
    pos = torch.randn(1, n_text, 96, generator=torch.Generator().manual_seed(1))
    neg = torch.randn(1, 4, 96, generator=torch.Generator().manual_seed(2))
    tiny.sample(patched, (1, 16, 1, 8, 8), pos, neg)
    return capture, n_text


def test_heatmap_node_saves_every_token_and_the_file_node_draws_any_word(pack, output_dir):
    from ditdaam_node_pack.ditdaam.mapfile import load_maps

    clip = krea_clip()
    capture, n_text = sampled_capture(pack, clip)
    image = torch.rand(1, 64, 64, 3)
    heatmap, from_file = pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"](), pack.NODE_CLASS_MAPPINGS["DitDaamHeatmapFile"]()
    assert pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"].OUTPUT_NODE is True  # saves even with nothing connected
    heatmap.render(capture, image, clip, PROMPT, "dog", 8, 1.0, 0.6, -1, True, "dit-daam/maps")
    heatmap.render(capture, image, clip, PROMPT, "dog", 8, 1.0, 0.6, -1, True, "dit-daam/maps")
    first, second = output_dir / "dit-daam" / "maps_00001_.ditdaam.npz", output_dir / "dit-daam" / "maps_00002_.ditdaam.npz"
    assert first.is_file() and second.is_file()
    saved = load_maps(first)
    assert saved.maps.shape[0] == n_text and saved.prompt == PROMPT and saved.image.size == (64, 64)
    assert saved.meta["count"] > 0 and saved.meta["blocks"]

    choices = pack.NODE_CLASS_MAPPINGS["DitDaamHeatmapFile"].INPUT_TYPES()["required"]["file"][0]
    assert set(choices) == {"dit-daam/maps_00002_.ditdaam.npz", "dit-daam/maps_00001_.ditdaam.npz"}
    _, overlays, masks = from_file.render("dit-daam/maps_00001_.ditdaam.npz", "wall, red hat", 8, 1.0, 0.6)
    _, _, live_masks = heatmap.render(capture, image, clip, PROMPT, "wall, red hat", 8, 1.0, 0.6, -1, False, "x")
    assert overlays.shape == (2, 64, 64, 3) and masks.shape == (2, 64, 64)
    assert torch.allclose(masks, live_masks, atol=2e-2)


def test_save_off_writes_nothing(pack, output_dir):
    clip = krea_clip()
    capture, _ = sampled_capture(pack, clip)
    pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]().render(capture, torch.rand(1, 64, 64, 3), clip, PROMPT, "dog", 8, 1.0, 0.6, -1,
                                                        False, "dit-daam/maps")
    assert list(output_dir.rglob("*")) == []


def test_file_node_refuses_paths_outside_the_output_folder(pack, output_dir, tmp_path):
    from ditdaam_node_pack.ditdaam.mapfile import save_maps

    outside = save_maps(tmp_path / "outside.ditdaam.npz", torch.rand(3, 4), (2, 2), [(0, 1), None, None], "a")
    with pytest.raises(ValueError):
        pack.NODE_CLASS_MAPPINGS["DitDaamHeatmapFile"]().render(f"../{outside.name}", "a", 8, 1.0, 0.6)


def test_spot_node_ranks_the_words_read_at_a_pixel(pack, output_dir):
    from ditdaam_node_pack.ditdaam.mapfile import save_maps
    from PIL import Image

    offsets = [(0, 1), (2, 5), (6, 8), (9, 10), (11, 14), (15, 18), None]  # "a dog in a red hat"
    maps = torch.full((len(offsets), 24), 0.1)
    maps[5, 1 * 6 + 2] = 0.9  # "hat" at row 1, col 2: pixels x 24-35, y 12-23
    picture = Image.new("RGB", (72, 48), (40, 40, 40))
    save_maps(output_dir / "dit-daam" / "maps_00001_.ditdaam.npz", maps, (4, 6), offsets, "a dog in a red hat", image=picture)
    node = pack.NODE_CLASS_MAPPINGS["DitDaamHeatmapSpot"]
    assert node.INPUT_TYPES()["required"]["file"][0] == ["dit-daam/maps_00001_.ditdaam.npz"]
    sheet, words = node().render("dit-daam/maps_00001_.ditdaam.npz", 30, 15, 2, 0.0, 0.6)
    assert sheet.dim() == 4 and sheet.shape[0] == 1 and sheet.shape[3] == 3
    assert words.splitlines()[1].split()[0] == "hat"


def test_spot_node_refuses_a_pixel_outside_the_picture(pack, output_dir):
    from ditdaam_node_pack.ditdaam.mapfile import save_maps
    from PIL import Image

    offsets = [(0, 1), (2, 5), (6, 8), (9, 10), (11, 14), (15, 18), None]
    save_maps(output_dir / "dit-daam" / "maps_00001_.ditdaam.npz", torch.rand(len(offsets), 24), (4, 6), offsets,
              "a dog in a red hat", image=Image.new("RGB", (72, 48)))
    with pytest.raises(ValueError, match="outside the 72x48 picture"):
        pack.NODE_CLASS_MAPPINGS["DitDaamHeatmapSpot"]().render("dit-daam/maps_00001_.ditdaam.npz", 100, 15, 2, 0.0, 0.6)


def test_file_nodes_share_one_walk_of_the_output_folder(pack, output_dir, monkeypatch):
    from ditdaam_node_pack.ditdaam.mapfile import save_maps

    nodes = pack.heatmap_nodes
    walks = []
    real = nodes.list_saved
    monkeypatch.setattr(nodes, "list_saved", lambda root: walks.append(root) or real(root))
    for name in ("DitDaamHeatmapFile", "DitDaamHeatmapSpot", "DitDaamHeatmapFile"):
        pack.NODE_CLASS_MAPPINGS[name].INPUT_TYPES()
    assert len(walks) == 1

    save_maps(output_dir / "dit-daam" / "maps_00001_.ditdaam.npz", torch.rand(3, 4), (2, 2), [(0, 1), None, None], "a")
    nodes.forget_saved_list()
    assert pack.NODE_CLASS_MAPPINGS["DitDaamHeatmapSpot"].INPUT_TYPES()["required"]["file"][0] == [
        "dit-daam/maps_00001_.ditdaam.npz"]


def test_heatmap_node_draws_the_run_that_made_its_picture(pack, output_dir):
    from ditdaam_node_pack.ditdaam.mapfile import load_maps

    clip = krea_clip()
    n_text = krea_text_len(ids_of(clip, PROMPT))
    patched, capture = pack.NODE_CLASS_MAPPINGS["DitDaamCapture"]().patch(tiny.krea2(), True, "all", 1)
    pos = torch.randn(1, n_text, 96, generator=torch.Generator().manual_seed(1))
    neg = torch.randn(1, 4, 96, generator=torch.Generator().manual_seed(2))
    tiny.sample(patched, (1, 16, 1, 8, 8), pos, neg)  # the pass that made the 64x64 picture: 4x4 tokens
    tiny.sample(patched, (1, 16, 1, 12, 12), pos, neg)  # another sampler on the same model, run later
    pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]().render(capture, torch.rand(1, 64, 64, 3), clip, PROMPT, "dog", 8, 1.0,
                                                        0.6, -1, True, "dit-daam/maps")
    assert load_maps(output_dir / "dit-daam" / "maps_00001_.ditdaam.npz").grid == (4, 4)


def test_krea2_prompt_made_of_template_words_is_found(pack):
    from ditdaam_node_pack.ditdaam.align import word_positions
    from ditdaam_node_pack.ditdaam.comfy_hook import prompt_offsets

    clip = krea_clip()
    ids = ids_of(clip, "background")
    offsets = prompt_offsets(clip.tokenize("background"), clip.tokenizer, "background", krea_text_len(ids), clip.tokenize(""))
    found, missing = word_positions("background", offsets, ["background"])
    assert missing == [] and found["background"] == [0]


def test_twofold_upscale_and_unmatched_size(pack, output_dir):
    from ditdaam_node_pack.ditdaam.mapfile import load_maps

    clip = krea_clip()
    pos = torch.randn(1, krea_text_len(ids_of(clip, PROMPT)), 96)
    patched, capture = pack.NODE_CLASS_MAPPINGS["DitDaamCapture"]().patch(tiny.krea2(), True, "all", 1)
    for size in (8, 16):
        tiny.sample(patched, (1, 16, 1, size, size), pos, torch.randn(1, 4, 96))
    node = pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]()
    node.render(capture, torch.rand(1, 64, 64, 3), clip, PROMPT, "dog", save_maps=True)
    node.render(capture, torch.rand(1, 64, 128, 3), clip, PROMPT, "dog", save_maps=True)
    assert [load_maps(p).grid for p in output_dir.rglob("*.npz")] == [(4, 4)]


def test_map_saving_requires_opt_in(pack, output_dir):
    node = pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]
    assert node.INPUT_TYPES()["optional"]["save_maps"][1]["default"] is False
    clip = krea_clip()
    capture, _ = sampled_capture(pack, clip)
    node().render(capture, torch.rand(1, 64, 64, 3), clip, PROMPT, "dog")
    assert not list(output_dir.iterdir())


def test_save_and_render_share_one_cpu_copy(pack, output_dir, monkeypatch):
    from unittest.mock import Mock

    clip = krea_clip()
    capture, _ = sampled_capture(pack, clip)
    record = capture.last()
    maps = Mock(wraps=record.maps)
    monkeypatch.setattr(record, "maps", maps)
    node = pack.NODE_CLASS_MAPPINGS["DitDaamHeatmap"]()
    node.render(capture, torch.rand(1, 64, 64, 3), clip, PROMPT, "dog", save_maps=True)
    assert maps.call_count == 1
