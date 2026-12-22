import json
from pathlib import Path

import torch
from diffusers import Krea2Transformer2DModel
from safetensors.torch import save_file

from ditdaam.lora import LoraChain, LoraFile
from ditdaam.models.krea2_raw import raw_fp8_module_names, raw_fp8_tensors
from ditdaam.quant import Int8Linear, load_streaming

FIX = Path(__file__).parent / "fixtures"


def fp8_file(tmp_path: Path) -> tuple[Path, dict]:
    torch.manual_seed(0)
    wq = torch.randn(8, 12)
    scale = torch.tensor(0.05)
    sd = {
        "blocks.0.attn.wq.weight": (wq / scale).to(torch.float8_e4m3fn),
        "blocks.0.attn.wq.weight_scale": scale,
        "blocks.0.mod.lin": torch.randn(6 * 4).to(torch.bfloat16),
        "blocks.0.prenorm.scale": torch.ones(4, dtype=torch.bfloat16),
    }
    path = tmp_path / "raw.safetensors"
    save_file(sd, str(path))
    return path, sd


def test_dequantises_and_renames(tmp_path: Path):
    path, sd = fp8_file(tmp_path)
    out = {k: thunk() for k, thunk in raw_fp8_tensors(path)}
    assert set(out) == {
        "transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.scale_shift_table", "transformer_blocks.0.norm1.weight",
    }
    expected = sd["blocks.0.attn.wq.weight"].float() * sd["blocks.0.attn.wq.weight_scale"]
    assert out["transformer_blocks.0.attn.to_q.weight"].equal(expected)
    assert out["transformer_blocks.0.scale_shift_table"].shape == (6, 4)


def test_merges_loras_into_dequantised_weight(tmp_path: Path):
    path, sd = fp8_file(tmp_path)
    lora = {"diffusion_model.blocks.0.attn.wq.lora_A.weight": torch.randn(2, 12),
            "diffusion_model.blocks.0.attn.wq.lora_B.weight": torch.randn(8, 2)}
    chain = LoraChain([LoraFile(lora, 0.7, raw_fp8_module_names(path))])
    out = dict(raw_fp8_tensors(path, chain))["transformer_blocks.0.attn.to_q.weight"]()
    base = sd["blocks.0.attn.wq.weight"].float() * sd["blocks.0.attn.wq.weight_scale"]
    expected = base + 0.7 * (lora["diffusion_model.blocks.0.attn.wq.lora_B.weight"] @ lora["diffusion_model.blocks.0.attn.wq.lora_A.weight"])
    assert torch.allclose(out, expected, atol=1e-6)


def test_module_names_are_the_linear_layers(tmp_path: Path):
    path, _ = fp8_file(tmp_path)
    assert raw_fp8_module_names(path) == {"blocks.0.attn.wq"}


def test_every_raw_key_maps_onto_the_full_model():
    """Key names of ComfyUI's krea2_raw_fp8_scaled.safetensors must fill the diffusers model exactly."""
    from ditdaam.models.krea2_raw import diffusers_key

    keys = json.loads((FIX / "krea2_raw_fp8_keys.json").read_text())
    config = json.loads((FIX / "krea2_transformer_config.json").read_text())
    with torch.device("meta"):
        model = Krea2Transformer2DModel.from_config(config)
    expected = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    mapped = {diffusers_key(k) for k in keys if not k.endswith(".weight_scale")}
    assert mapped == expected


def test_load_streaming_from_a_tensor_source(tmp_path: Path):
    """``source=`` feeds (key, thunk) pairs instead of the folder's safetensors files."""
    from test_quant import tiny_krea

    ref = tiny_krea()
    ref.save_pretrained(tmp_path)
    for f in tmp_path.glob("*.safetensors"):
        f.unlink()  # config only: tensors must come from the source
    sd = ref.state_dict()
    source = ((k, (lambda v=v: v.clone())) for k, v in sd.items())
    quantize = lambda name, m: name.startswith("transformer_blocks.")
    model = load_streaming(Krea2Transformer2DModel, tmp_path, device="cpu", dtype=torch.float32,
                           quantize=quantize, source=source)
    assert isinstance(model.transformer_blocks[0].attn.to_q, Int8Linear)
    assert model.img_in.weight.equal(sd["img_in.weight"])


def test_merges_bias_diffs(tmp_path: Path):
    sd = {"first.weight": torch.randn(4, 3).to(torch.bfloat16), "first.bias": torch.ones(4, dtype=torch.bfloat16)}
    path = tmp_path / "raw.safetensors"
    save_file(sd, str(path))
    lora = {"diffusion_model.first.diff_b": torch.arange(4.0)}
    chain = LoraChain([LoraFile(lora, 0.4, raw_fp8_module_names(path))])
    out = dict(raw_fp8_tensors(path, chain))["img_in.bias"]()
    assert torch.allclose(out, 1 + 0.4 * torch.arange(4.0))
