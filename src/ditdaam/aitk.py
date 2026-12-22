"""Write sheets outside samples/ so the trainer does not list them as generated samples."""

from __future__ import annotations

import functools
import os
import sys
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass

from PIL import Image

from .align import context_offsets, piece_offsets, token_pieces
from .live import LiveCapture, parse_blocks
from .mapfile import SUFFIX
from .mapfile import save_maps as write_maps
from .sdpa_hook import TorchCapture
from .sheet import draw, pick_words

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
KREA2_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
KREA2_START_IDX = 34
KREA2_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

_said: set[str] = set()


def _say(message: str) -> None:
    if message not in _said:
        _said.add(message)
        print(f"[dit-daam] {message}")


@dataclass
class Settings:
    enabled: bool = False
    words: list[str] | None = None
    blocks: str | None = None
    every: int = 1
    max_words: int = 8
    smooth: float = 1.0
    save_maps: bool = False

    @classmethod
    def from_sample(cls, kwargs: Mapping, env: Mapping | None = None) -> Settings:
        env = os.environ if env is None else env
        enabled = bool(kwargs.get("heatmaps", False))
        if env.get("DITDAAM_HEATMAPS") is not None:
            enabled = env["DITDAAM_HEATMAPS"].strip().lower() not in ("", "0", "false", "no", "off")
        words = kwargs.get("heatmap_words")
        return cls(
            enabled=enabled,
            words=pick_words("", words) or None if words else None,
            blocks=kwargs.get("heatmap_blocks"),
            every=int(kwargs.get("heatmap_every", 1)),
            max_words=int(kwargs.get("heatmap_max_words", 8)),
            smooth=float(kwargs.get("heatmap_smooth", 1.0)),
            save_maps=kwargs.get("heatmap_save_maps") is True,
        )


def heatmap_path(image_path: str) -> str | None:
    folder, name = os.path.split(image_path)
    if not name.lower().endswith(IMAGE_EXTENSIONS):
        return None
    parent, last = os.path.split(folder)
    return os.path.join(parent if last == "samples" else folder, "heatmaps", name)


def offsets_from_ids(ids, decode: Callable, prompt: str, n_text: int, drop: int = 0, template_ids=None) -> list | None:
    """The empty template distinguishes prompt text from identical words in the system message."""
    template = None if template_ids is None else "".join(token_pieces(decode, template_ids))
    offsets = piece_offsets(token_pieces(decode, ids), prompt, template)
    return None if offsets is None else context_offsets(offsets[drop:], n_text)


def _decoder(tokenizer) -> Callable:
    return lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def krea2_offsets(sd, prompt: str, n_text: int) -> list | None:
    """Use the loaded encoder's prefix length when its template differs from the default."""
    module = sys.modules.get(type(sd).__module__.rsplit(".", 1)[0] + ".src.text_encoder")
    prefix = getattr(module, "PROMPT_TEMPLATE_ENCODE_PREFIX", KREA2_PREFIX)
    suffix = getattr(module, "PROMPT_TEMPLATE_ENCODE_SUFFIX", KREA2_SUFFIX)
    start = getattr(module, "PROMPT_TEMPLATE_ENCODE_START_IDX", KREA2_START_IDX)
    limit = getattr(sd, "max_text_length", 512) + start

    def encode(text):
        return sd.tokenizer(prefix + text + suffix, truncation=True, max_length=limit).input_ids

    return offsets_from_ids(encode(prompt), _decoder(sd.tokenizer), prompt, n_text, drop=start, template_ids=encode(""))


def moss_offsets(sd, prompt: str, n_text: int) -> list | None:
    limit = getattr(sd, "max_text_length", 4096)

    def encode(text):
        return sd.tokenizer(sd._chat(text), truncation=True, max_length=limit).input_ids

    return offsets_from_ids(encode(prompt), _decoder(sd.tokenizer), prompt, n_text, template_ids=encode(""))


OFFSETS: dict[str, Callable] = {"krea2": krea2_offsets, "moss_image": moss_offsets}


class _Session:
    def __init__(self, sd, settings: Settings) -> None:
        self.sd, self.settings = sd, settings
        self._orig_single = None
        self._configs: list = []
        self._pending: dict[int, LiveCapture] = {}

    def attach(self, image_configs) -> None:
        self._orig_single = self.sd.generate_single_image
        self.sd.generate_single_image = self._single
        for cfg in image_configs:
            cfg.save_image_atomic = functools.partial(self._save, cfg, cfg.save_image_atomic)
            self._configs.append(cfg)

    def detach(self) -> None:
        self.sd.__dict__.pop("generate_single_image", None)
        for cfg in self._configs:
            cfg.__dict__.pop("save_image_atomic", None)

    def _single(self, *args, **kwargs):
        capture = live = None
        try:
            gen_config, cond = args[1], args[2]
            model = getattr(self.sd, "model", None)
            model = getattr(self.sd, "unet", None) if model is None else model
            live = LiveCapture(blocks=parse_blocks(self.settings.blocks), every=self.settings.every)
            capture = TorchCapture(model, live, cond_text=getattr(cond, "text_embeds", None))
        except Exception as exc:  # noqa: BLE001 - never cost a sample
            _say(f"no heatmap: {exc}")
        if capture is None:
            return self._orig_single(*args, **kwargs)
        live.begin_run()
        with capture:
            image = self._orig_single(*args, **kwargs)
        self._pending[id(gen_config)] = live
        return image

    def _save(self, cfg, original, image, *args, **kwargs):
        result = original(image, *args, **kwargs)
        live = self._pending.pop(id(cfg), None)
        if live is not None:
            try:
                self._write(cfg, image, live, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                _say(f"heatmap not written: {type(exc).__name__}: {exc}")
        return result

    def _write(self, cfg, image, live: LiveCapture, *args, **kwargs) -> None:
        for problem in live.problems:
            _say(problem)
        rec = live.last()
        if rec is None:
            _say("no heatmap: no attention call of the sample was captured (no forward carried the prompt's text "
                 "in a layout dit-daam knows)")
            return
        picture = image[0] if isinstance(image, (list, tuple)) and image else image
        if not isinstance(picture, Image.Image):
            return
        path = heatmap_path(cfg.get_image_path(*args, **kwargs))
        if path is None:
            return
        arch = getattr(self.sd, "arch", None)
        if arch not in OFFSETS:
            _say(f"no heatmap: no prompt-to-token mapping for arch {arch!r} (known: {sorted(OFFSETS)})")
            return
        prompt = cfg.prompt
        offsets = OFFSETS[arch](self.sd, prompt, rec.text_len)
        if offsets is None:
            _say("no heatmap: the prompt was not found in its own tokens")
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        maps = rec.maps()
        if self.settings.save_maps:
            write_maps(os.path.splitext(path)[0] + SUFFIX, maps, rec.grid, offsets, prompt, image=picture,
                       meta={"blocks": sorted(rec.blocks), "steps": sorted(rec.steps), "count": rec.count,
                             "host": "ai-toolkit", "arch": arch})
        sheet, overlays, _ = draw(picture, maps, rec.grid, prompt, offsets, self.settings.words,
                                  self.settings.max_words, self.settings.smooth)
        if not overlays:
            _say("no heatmap sheet: no matching prompt words")
            return
        sheet.convert("RGB").save(path)


def install(base_model_cls=None, sample_config_cls=None, trainer_cls=None) -> None:
    """Bind heatmap settings to the trainer's active sample config. Safe to call twice."""
    if base_model_cls is None:
        from toolkit.models.base_model import BaseModel as base_model_cls

        try:
            from jobs.process import BaseSDTrainProcess as trainer_cls
        except ImportError:
            _say("no training process found, using standalone sample settings")
    if sample_config_cls is None:
        from toolkit.config_modules import SampleConfig as sample_config_cls
    if getattr(base_model_cls.generate_images, "_ditdaam", False):
        return
    defaults = Settings.from_sample({})
    active = ContextVar("ditdaam_sample", default=defaults)

    original_init = sample_config_cls.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        try:
            self._ditdaam_settings = Settings.from_sample(kwargs)
        except Exception as exc:  # noqa: BLE001
            self._ditdaam_settings = defaults
            _say(f"heatmap settings ignored: {exc}")
        if trainer_cls is None:
            active.set(self._ditdaam_settings)

    sample_config_cls.__init__ = init

    if trainer_cls is not None:
        original_sample = trainer_cls.sample

        @functools.wraps(original_sample)
        def sample(self, step=None, is_first=False):
            config = self.first_sample_config if is_first else self.sample_config
            token = active.set(getattr(config, "_ditdaam_settings", defaults))
            try:
                return original_sample(self, step, is_first)
            finally:
                active.reset(token)

        trainer_cls.sample = sample

    original_generate = base_model_cls.generate_images

    @functools.wraps(original_generate)
    def generate_images(self, image_configs, *args, **kwargs):
        settings = active.get()
        if not settings.enabled:
            return original_generate(self, image_configs, *args, **kwargs)
        session = _Session(self, settings)
        try:
            session.attach(image_configs)
        except Exception as exc:  # noqa: BLE001
            session.detach()
            _say(f"no heatmaps: {exc}")
            return original_generate(self, image_configs, *args, **kwargs)
        try:
            return original_generate(self, image_configs, *args, **kwargs)
        finally:
            session.detach()

    generate_images._ditdaam = True
    base_model_cls.generate_images = generate_images
