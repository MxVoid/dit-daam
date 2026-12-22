from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ditdaam.lora import LoraChain, LoraFile

FX = torch.load(Path(__file__).parent / "fixtures" / "comfy_fixtures.pt")["lora"]
MODULES = {"blocks.0.attn.wq", "blocks.0.attn.wk", "blocks.0.attn.wv"}


def chain_from_fixture():
    return LoraChain([
        LoraFile(FX["a"], FX["strengths"][0], MODULES),
        LoraFile(FX["b"], FX["strengths"][1], MODULES),
    ])


@pytest.mark.parametrize("module", ["blocks.0.attn.wq", "blocks.0.attn.wk"])
def test_stacked_lora_and_lokr_match_comfyui(module):
    key = f"diffusion_model.{module}.weight"
    out = chain_from_fixture().apply(module, FX["base"][key].clone().float())
    assert torch.allclose(out, FX["merged"][key], atol=1e-6, rtol=1e-6)


def test_untouched_module_is_returned_unchanged():
    w = torch.randn(8, 12)
    assert chain_from_fixture().apply("blocks.0.attn.wv", w.clone()).equal(w)


def test_kohya_underscore_names_resolve_to_modules():
    lf = LoraFile(FX["a"], 1.0, MODULES)
    assert lf.modules == {"blocks.0.attn.wq", "blocks.0.attn.wk"}
    assert lf.unmatched == []


def test_unknown_module_is_reported_not_applied():
    sd = {"lora_unet_txtmlp_9.lora_down.weight": torch.ones(2, 4), "lora_unet_txtmlp_9.lora_up.weight": torch.ones(3, 2)}
    lf = LoraFile(sd, 1.0, MODULES)
    assert lf.modules == set() and lf.unmatched == ["lora_unet_txtmlp_9"]


def test_unsupported_format_raises():
    sd = {"diffusion_model.blocks.0.attn.wq.hada_w1_a": torch.ones(2, 2)}
    with pytest.raises(ValueError, match="hada_w1_a"):
        LoraFile(sd, 1.0, MODULES)


def test_reads_safetensors_file(tmp_path: Path):
    path = tmp_path / "l.safetensors"
    save_file({k: v.contiguous() for k, v in FX["b"].items()}, str(path))
    key = "diffusion_model.blocks.0.attn.wk.weight"
    from_file = LoraChain([LoraFile(path, 1.9, MODULES)]).apply("blocks.0.attn.wk", FX["base"][key].clone())
    from_dict = LoraChain([LoraFile(FX["b"], 1.9, MODULES)]).apply("blocks.0.attn.wk", FX["base"][key].clone())
    assert from_file.equal(from_dict)


def test_bias_diffs_add_strength_times_diff():
    """Turbo LoRA's ``.diff_b`` tensors: ComfyUI adds ``strength * diff`` to the layer's bias."""
    names = {"first", "tmlp.0"}
    sd = {"diffusion_model.first.diff_b": torch.tensor([1.0, -2.0], dtype=torch.bfloat16)}
    chain = LoraChain([LoraFile(sd, 0.4, names), LoraFile(sd, 0.5, names)])
    assert chain.bias_modules == {"first"} and chain.modules == set()
    out = chain.apply_bias("first", torch.tensor([10.0, 10.0]))
    assert torch.allclose(out, torch.tensor([10.0 + 0.9, 10.0 - 1.8]))
    assert chain.apply_bias("tmlp.0", torch.zeros(2)).equal(torch.zeros(2))
