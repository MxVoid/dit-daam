"""ai-toolkit integration against stand-ins that reproduce BaseModel.generate_images' call order
(generate_single_image, then gen_config.save_image_atomic). The real model code is in test_aitk_models.py."""

import os
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ditdaam import aitk
from ditdaam.capture import Layout
from ditdaam.sdpa_hook import PROVIDERS, Call

VENDOR = Path(__file__).parent.parent / ".vendor" / "ai-toolkit"
PROMPT = "a dog in a red hat"
WORDS = PROMPT.split()


class Tokenizer:
    """One token per word (with its leading space)."""

    def __call__(self, text, **kwargs):
        return type("Enc", (), {"input_ids": list(range(len(re.findall(r"\s*\S+", text))))})()

    def pieces(self, text):
        return re.findall(r"\s*\S+", text)


class FakeTransformer(nn.Module):
    def forward(self, image, text):
        n_text, n_image = text.shape[1], image.shape[1]
        g = torch.Generator().manual_seed(0)
        q, k = torch.randn(1, 2, n_text + n_image, 4, generator=g), torch.randn(1, 2, n_text + n_image, 4, generator=g)
        F.scaled_dot_product_attention(q, k, k)
        return image


def fake_provider(module, args, kwargs):
    _, text = args
    return Call(Layout(slice(text.shape[1], text.shape[1] + 4), 0, text.shape[1], (2, 2)), text.shape[1] + 4, text)


class Embeds:
    def __init__(self, text_embeds):
        self.text_embeds = text_embeds


class SampleConfig:
    def __init__(self, **kwargs):
        self.sample_every = kwargs.get("sample_every", 100)


class GenConfig:
    def __init__(self, folder, name, prompt=PROMPT):
        self.output_folder, self.name, self.prompt, self.saved = str(folder), name, prompt, 0

    def get_image_path(self, count=0, max_count=0):
        return os.path.join(self.output_folder, self.name)

    def save_image_atomic(self, image, count=0, max_count=0):
        os.makedirs(self.output_folder, exist_ok=True)
        image.save(self.get_image_path(count, max_count))
        self.saved += 1


class BaseModel:
    arch = "fake"

    def __init__(self):
        self.model = FakeTransformer()
        self.tokenizer = Tokenizer()

    def generate_single_image(self, pipeline, gen_config, conditional_embeds, unconditional_embeds, generator, extra):
        for _ in range(2):  # two steps, prompt then negative prompt
            self.model(torch.zeros(1, 4, 4), conditional_embeds.text_embeds[0][None])
            self.model(torch.zeros(1, 4, 4), unconditional_embeds.text_embeds[0][None])
        return Image.new("RGB", (64, 64), (40, 90, 160))

    def generate_images(self, image_configs, sampler=None, pipeline=None):
        for i, gen_config in enumerate(image_configs):
            cond, uncond = Embeds([torch.ones(len(WORDS), 8)]), Embeds([torch.zeros(len(WORDS), 8)])  # one token per word
            img = self.generate_single_image(pipeline, gen_config, cond, uncond, None, {})
            gen_config.save_image_atomic(img, i)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setitem(PROVIDERS, "FakeTransformer", fake_provider)
    monkeypatch.setitem(aitk.OFFSETS, "fake", lambda sd, prompt, n_text: aitk.offsets_from_ids(
        list(range(n_text)), lambda ids: "".join(sd.tokenizer.pieces(prompt)[: len(ids)]), prompt, n_text))
    monkeypatch.delenv("DITDAAM_HEATMAPS", raising=False)
    aitk._said.clear()
    Model = type("BaseModel", (BaseModel,), {})
    Sample = type("SampleConfig", (SampleConfig,), {})
    aitk.install(Model, Sample)
    yield Model, Sample
    aitk.current = aitk.Settings()


def test_settings_from_the_sample_section_and_environment():
    s = aitk.Settings.from_sample({"heatmaps": True, "heatmap_words": "dog, hat", "heatmap_blocks": "1-3", "heatmap_every": 2}, {})
    assert (s.enabled, s.words, s.blocks, s.every) == (True, ["dog", "hat"], "1-3", 2)
    assert aitk.Settings.from_sample({}, {}).enabled is False
    assert aitk.Settings.from_sample({"heatmaps": True}, {"DITDAAM_HEATMAPS": "0"}).enabled is False
    assert aitk.Settings.from_sample({}, {"DITDAAM_HEATMAPS": "1"}).enabled is True


def test_maps_are_saved_only_when_enabled():
    assert aitk.Settings.from_sample({"heatmaps": True}, {}).save_maps is False
    assert aitk.Settings.from_sample({"heatmap_save_maps": "false"}, {}).save_maps is False
    assert aitk.Settings.from_sample({"heatmap_save_maps": True}, {}).save_maps is True
    assert aitk.Settings.from_sample({"heatmaps": True, "heatmap_save_maps": False}, {}).save_maps is False


def test_saved_maps_draw_any_word_of_the_sample_later(env, tmp_path):
    from ditdaam.mapfile import load_maps

    Model, Sample = env
    Sample(heatmaps=True, heatmap_save_maps=True, heatmap_words=["dog"])
    Model().generate_images([GenConfig(tmp_path / "samples", "s0.jpg")])
    saved = load_maps(tmp_path / "heatmaps" / "s0.ditdaam.npz")
    assert saved.prompt == PROMPT and saved.maps.shape[0] == len(WORDS) and saved.image.size == (64, 64)
    _, overlays, _ = saved.draw(["hat", "red"])  # words that were not on the sheet
    assert len(overlays) == 2


def test_save_off_writes_only_the_sheet(env, tmp_path):
    Model, Sample = env
    Sample(heatmaps=True, heatmap_save_maps=False, heatmap_words=["dog"])
    Model().generate_images([GenConfig(tmp_path / "samples", "s0.jpg")])
    assert [p.name for p in (tmp_path / "heatmaps").iterdir()] == ["s0.jpg"]


def test_heatmap_path_is_a_sibling_folder_of_samples():
    assert aitk.heatmap_path("/job/samples/a_000250_0.jpg") == "/job/heatmaps/a_000250_0.jpg"
    assert aitk.heatmap_path("/job/other/a.webp") == "/job/other/heatmaps/a.webp"
    assert aitk.heatmap_path("/job/samples/clip.mp4") is None


def test_off_by_default_nothing_is_wrapped_or_written(env, tmp_path):
    Model, Sample = env
    Sample(sample_every=250)
    sd, cfg = Model(), GenConfig(tmp_path / "samples", "s0.jpg")
    sd.generate_images([cfg])
    assert cfg.saved == 1 and not (tmp_path / "heatmaps").exists()
    assert "generate_single_image" not in sd.__dict__ and "save_image_atomic" not in cfg.__dict__


def test_on_writes_one_sheet_per_sample_next_to_samples(env, tmp_path):
    Model, Sample = env
    Sample(heatmaps=True, heatmap_save_maps=True, heatmap_words=["dog", "hat"])
    sd = Model()
    cfgs = [GenConfig(tmp_path / "samples", "s0.jpg"), GenConfig(tmp_path / "samples", "s1.jpg")]
    sd.generate_images(cfgs)
    assert sorted(p.name for p in (tmp_path / "heatmaps").iterdir()) == ["s0.ditdaam.npz", "s0.jpg", "s1.ditdaam.npz", "s1.jpg"]
    assert sorted(p.name for p in (tmp_path / "samples").iterdir()) == ["s0.jpg", "s1.jpg"]
    sheet = Image.open(tmp_path / "heatmaps" / "s0.jpg")
    assert sheet.size[0] > sheet.size[1]  # image + two words side by side
    assert "generate_single_image" not in sd.__dict__ and "save_image_atomic" not in cfgs[0].__dict__
    assert F.scaled_dot_product_attention.__module__.startswith("torch")


def test_capture_failure_still_saves_the_sample(env, tmp_path, monkeypatch, capsys):
    Model, Sample = env
    Sample(heatmaps=True)
    monkeypatch.setitem(PROVIDERS, "FakeTransformer", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    sd, cfg = Model(), GenConfig(tmp_path / "samples", "s0.jpg")
    sd.generate_images([cfg])
    assert cfg.saved == 1 and (tmp_path / "samples" / "s0.jpg").exists()
    assert not (tmp_path / "heatmaps").exists() and "boom" in capsys.readouterr().out


def test_sheet_writer_failure_still_saves_the_sample(env, tmp_path, monkeypatch, capsys):
    Model, Sample = env
    Sample(heatmaps=True)
    monkeypatch.setattr(aitk, "draw", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk")))
    sd, cfg = Model(), GenConfig(tmp_path / "samples", "s0.jpg")
    sd.generate_images([cfg])
    assert cfg.saved == 1 and "disk" in capsys.readouterr().out


def test_unknown_model_is_named_once_and_training_goes_on(env, tmp_path, monkeypatch, capsys):
    Model, Sample = env
    Sample(heatmaps=True)
    monkeypatch.delitem(PROVIDERS, "FakeTransformer")
    sd = Model()
    sd.generate_images([GenConfig(tmp_path / "samples", "s0.jpg"), GenConfig(tmp_path / "samples", "s1.jpg")])
    out = capsys.readouterr().out
    assert out.count("FakeTransformer") == 1 and not (tmp_path / "heatmaps").exists()
    assert len(list((tmp_path / "samples").iterdir())) == 2


def test_install_twice_wraps_once(env):
    Model, Sample = env
    wrapped = Model.generate_images
    aitk.install(Model, Sample)
    assert Model.generate_images is wrapped


@pytest.mark.skipif(not VENDOR.exists(), reason="no .vendor/ai-toolkit checkout")
def test_ai_toolkit_still_has_the_call_sites_this_relies_on():
    base = (VENDOR / "toolkit" / "models" / "base_model.py").read_text()
    assert "def generate_images(" in base and "img = self.generate_single_image(" in base
    assert "gen_config.save_image_atomic(img, i)" in base
    config = (VENDOR / "toolkit" / "config_modules.py").read_text()
    assert "class SampleConfig:" in config and "def get_image_path(self, count: int = 0, max_count=0):" in config
    assert "def save_image_atomic(self, image, count: int = 0, max_count=0):" in config
    ext = (VENDOR / "toolkit" / "extension.py").read_text()
    assert "extension_folders = ['extensions', 'extensions_built_in']" in ext
    for arch, cls, src in (("krea2", "Krea2Model", "krea2/krea2.py"), ("moss_image", "MossImageModel", "moss_image/moss_image.py")):
        text = (VENDOR / "extensions_built_in" / "diffusion_models" / src).read_text()
        assert f'arch = "{arch}"' in text and "self.model = transformer" in text and arch in aitk.OFFSETS


def test_a_sample_with_nothing_captured_says_so(env, tmp_path, monkeypatch, capsys):
    Model, Sample = env
    Sample(heatmaps=True)
    monkeypatch.setitem(PROVIDERS, "FakeTransformer", lambda *a: None)
    sd, cfg = Model(), GenConfig(tmp_path / "samples", "s0.jpg")
    sd.generate_images([cfg])
    assert cfg.saved == 1 and "no heatmap" in capsys.readouterr().out


def test_failure_after_one_step_keeps_only_the_sample(env, tmp_path, monkeypatch):
    Model, Sample = env
    Sample(heatmaps=True)
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("second step failed")
        return fake_provider(*args)

    monkeypatch.setitem(PROVIDERS, "FakeTransformer", interrupted)
    cfg = GenConfig(tmp_path / "samples", "s0.jpg")
    Model().generate_images([cfg])
    assert cfg.saved == 1 and not (tmp_path / "heatmaps").exists()


def test_first_sample_and_regular_settings_stay_with_each_job(tmp_path, monkeypatch):
    monkeypatch.delenv("DITDAAM_HEATMAPS", raising=False)
    seen = []

    class Model:
        def generate_images(self, image_configs):
            seen.append(getattr(self.generate_single_image.__self__, "settings", None))

        def generate_single_image(self):
            pass

    class Sample(SampleConfig):
        pass

    class Trainer:
        def __init__(self, word):
            self.sample_config = Sample(heatmaps=True, heatmap_words=[word])
            self.first_sample_config = Sample(heatmaps=False)
            self.sd = Model()

        def sample(self, step=None, is_first=False):
            self.sd.generate_images([])

    aitk.install(Model, Sample, Trainer)
    a, b = Trainer("dog"), Trainer("cat")
    a.sample(0, True)
    a.sample(100)
    b.sample(step=200)
    a.sample(is_first=True)
    assert [s.words if s else None for s in seen] == [None, ["dog"], ["cat"], None]
