"""Capture through torch.nn.functional.scaled_dot_product_attention, on a stand-in transformer. The real
ai-toolkit model classes are exercised in tests/test_aitk_models.py."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ditdaam.capture import Layout
from ditdaam.core import mean_text_attention
from ditdaam.live import LiveCapture
from ditdaam.sdpa_hook import (
    PROVIDERS,
    Call,
    TorchCapture,
    UnsupportedModel,
    provider_for,
)


class Toy(nn.Module):
    """[text | image] joint attention with grouped-query keys and a key mask, plus a text-only call."""

    def __init__(self, blocks=2):
        super().__init__()
        self.n_blocks = blocks
        self.seen = []

    def qk(self, length, block):
        g = torch.Generator().manual_seed(50 + block)
        return torch.randn(1, 4, length, 8, generator=g), torch.randn(1, 2, length, 8, generator=g)

    def forward(self, image, text):
        n_text, n_image = text.shape[1], image.shape[1]
        q, k = self.qk(n_text, 99)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)  # text refiner: not an image->text call
        length = n_text + n_image + 2  # two padding tokens at the end, masked out
        mask = torch.ones(1, 1, length, length, dtype=torch.bool)
        mask[..., -2:] = False
        out = image
        for i in range(self.n_blocks):
            q, k = self.qk(length, i)
            self.seen.append(F.scaled_dot_product_attention(q, k, k, attn_mask=mask, enable_gqa=True))
        return out


def toy_provider(module, args, kwargs):
    image, text = args
    n_text, n_image = text.shape[1], image.shape[1]
    return Call(Layout(slice(n_text, n_text + n_image), 0, n_text, (2, 2)), n_text + n_image, text)


def test_patch_is_installed_only_inside_the_context_and_restored_on_error():
    original = F.scaled_dot_product_attention
    try:
        with TorchCapture(Toy(), LiveCapture(), provider=toy_provider):
            assert F.scaled_dot_product_attention is not original
            raise KeyError("x")
    except KeyError:
        pass
    assert F.scaled_dot_product_attention is original


def test_capture_matches_the_maths_and_output_is_untouched():
    model, live = Toy(), LiveCapture()
    image, text = torch.zeros(1, 4, 8), torch.ones(1, 3, 8)
    plain = [t.clone() for t in (model(image, text), *model.seen)]
    model.seen.clear()
    with TorchCapture(model, live, provider=toy_provider):
        model(image, text)
    assert all(torch.equal(a, b) for a, b in zip(plain[1:], model.seen))
    rec = live.last()
    assert (rec.count, rec.blocks, rec.steps, rec.grid, rec.text_len) == (2, {0, 1}, {0}, (2, 2), 3)
    want = sum(mean_text_attention(q[0][:, 3:7], k[0][:, :3]).T for q, k in (model.qk(9, 0), model.qk(9, 1))) / 2
    assert torch.allclose(rec.maps(), want, atol=1e-6)


def test_only_the_conditional_text_is_captured_and_each_such_call_is_a_step():
    model, live = Toy(blocks=1), LiveCapture()
    cond, uncond = torch.ones(1, 3, 8), torch.zeros(1, 3, 8)
    with TorchCapture(model, live, cond_text=[cond[0]], provider=toy_provider):
        for _ in range(3):
            model(torch.zeros(1, 4, 8), cond)
            model(torch.zeros(1, 4, 8), uncond)
    assert live.last().steps == {0, 1, 2} and live.last().count == 3


def test_step_filter_counts_conditional_calls():
    model, live = Toy(blocks=1), LiveCapture(every=2)
    with TorchCapture(model, live, provider=toy_provider):
        for _ in range(4):
            model(torch.zeros(1, 4, 8), torch.ones(1, 3, 8))
    assert live.last().steps == {0, 2}


def test_capture_error_does_not_break_the_forward():
    model, live = Toy(), LiveCapture()
    live.observe = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    with TorchCapture(model, live, provider=toy_provider):
        out = model(torch.zeros(1, 4, 8), torch.ones(1, 3, 8))
    assert out.shape == (1, 4, 8) and live.active is False and len(model.seen) == 2


def test_unknown_model_is_refused_with_its_name():
    assert provider_for(Toy()) is None
    with pytest.raises(UnsupportedModel, match="Toy"):
        TorchCapture(Toy(), LiveCapture())
    assert {"SingleStreamDiT", "MossImageTransformer"} <= set(PROVIDERS)
