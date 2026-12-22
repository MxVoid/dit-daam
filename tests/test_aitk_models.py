"""The PyTorch hook on ai-toolkit's real Krea 2 and MOSS-Image transformer code (tiny random weights, CPU).

Needs the ai-toolkit checkout under .vendor/ai-toolkit (git clone ostris/ai-toolkit, commit beb9482). Only the
two model source files are loaded; ai-toolkit's loader mixin is replaced by an empty class."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from ditdaam.live import LiveCapture
from ditdaam.sdpa_hook import TorchCapture

AITK = Path(__file__).parent.parent / ".vendor" / "ai-toolkit"
MODELS = AITK / "extensions_built_in" / "diffusion_models"
pytestmark = pytest.mark.skipif(not MODELS.exists(), reason="no .vendor/ai-toolkit checkout")


def load(path: Path, name: str):
    for mod in ("toolkit", "toolkit.models", "toolkit.models.v2", "toolkit.models.v2._mixin"):
        sys.modules.setdefault(mod, types.ModuleType(mod))
    sys.modules["toolkit.models.v2._mixin"].OstrisModelMixin = type("OstrisModelMixin", (), {})
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        if p.ndim >= 2:
            p.data = torch.randn(p.shape, generator=g) * 0.05
    return model.eval()


def naive(q, k):
    """[heads, n_image, dim], [key heads, n_text, dim] -> [n_text, n_image]."""
    k = k.repeat_interleave(q.shape[0] // k.shape[0], dim=0)
    return (q.double() @ k.double().transpose(-1, -2) / q.shape[-1] ** 0.5).softmax(-1).mean(0).T.float()


def krea_inputs(mm, n_text, seed):
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(1, 16, 64, generator=g)  # 8x8 latent, patch 2
    context = torch.randn(1, n_text, 3, 32, generator=g)
    pos = torch.zeros(1, n_text + 16, 3)
    pos[0, n_text:, 1] = torch.arange(4).repeat_interleave(4).float()
    pos[0, n_text:, 2] = torch.arange(4).repeat(4).float()
    return {"img": img, "context": context, "t": torch.tensor([0.7]), "pos": pos, "mask": torch.ones(1, n_text + 16, dtype=torch.bool)}


def test_krea2_real_model(monkeypatch):
    mm = load(MODELS / "krea2" / "src" / "mmdit.py", "aitk_krea2_mmdit")
    model = randomize(mm.SingleStreamDiT(mm.SingleMMDiTConfig(
        features=96, tdim=32, txtdim=32, heads=6, multiplier=2, layers=3, patch=2, channels=16, kvheads=2,
        txtlayers=3, txtheads=4, txtkvheads=4)))
    cond, uncond = krea_inputs(mm, 5, 1), krea_inputs(mm, 4, 2)
    calls, original = [], mm.attention
    monkeypatch.setattr(mm, "attention", lambda q, k, v, **kw: (calls.append((q.clone(), k.clone())), original(q, k, v, **kw))[1])
    with torch.no_grad():
        plain = model(**cond)
        calls.clear()
        live = LiveCapture()
        with TorchCapture(model, live, cond_text=cond["context"]):
            captured = model(**cond)
            model(**uncond)
    assert torch.equal(plain, captured) and bool(torch.isfinite(plain).all())
    # [text 5 | image 16 | padding up to 256]
    main = [(q[0], k[0]) for q, k in calls[:7] if q.shape[2] == 256]
    assert len(main) == 3
    want = sum(naive(q[:, 5:21], k[:, :5]) for q, k in main) / 3
    rec = live.last()
    assert (rec.grid, rec.text_len, rec.count, rec.blocks, rec.steps) == ((4, 4), 5, 3, {0, 1, 2}, {0})
    assert len(live.records) == 1 and torch.allclose(rec.maps(), want, atol=1e-5)


def test_moss_real_model(monkeypatch):
    tm = load(MODELS / "moss_image" / "src" / "transformer.py", "aitk_moss_transformer")
    model = randomize(tm.MossImageTransformer(tm.MossImageParams(
        dim=96, ffn_dim=128, num_heads=4, num_layers=3, text_dim=32, freq_dim=32, latent_channels=8)))
    g = torch.Generator().manual_seed(3)
    hidden, text, other = torch.randn(1, 8, 4, 4, generator=g), torch.randn(1, 5, 32, generator=g), torch.randn(1, 5, 32, generator=g)
    calls, original = [], tm._attention

    def spy(q, k, v, rope, heads, *args, **kwargs):
        shape = (*q.shape[:2], heads, q.shape[-1] // heads)
        calls.append((tm._rotate(q.reshape(shape), rope).transpose(1, 2)[0], tm._rotate(k.reshape(shape), rope).transpose(1, 2)[0]))
        return original(q, k, v, rope, heads, *args, **kwargs)

    monkeypatch.setattr(tm, "_attention", spy)
    t = torch.tensor([700.0])
    with torch.no_grad():
        plain = model(hidden, t, text)
        calls.clear()
        live = LiveCapture()
        with TorchCapture(model, live, cond_text=text):
            captured = model(hidden, t, text)
            model(hidden, t, other)  # negative prompt
            model(hidden, t, text, skip_layers=[1])  # skip-layer guidance branch
    assert torch.equal(plain, captured) and bool(torch.isfinite(plain).all())
    # [image 16 | text 5]
    main = [(q, k) for q, k in calls if q.shape[1] == 21][:3]
    want = sum(naive(q[:, :16], k[:, 16:21]) for q, k in main) / 3
    rec = live.last()
    assert (rec.grid, rec.text_len, rec.count, rec.blocks, rec.steps) == ((4, 4), 5, 3, {0, 1, 2}, {0})
    assert len(live.records) == 1 and torch.allclose(rec.maps(), want, atol=1e-5)
