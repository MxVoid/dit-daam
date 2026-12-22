import pytest
import torch
from diffusers import Krea2Pipeline, Krea2Transformer2DModel
from torch import nn

from ditdaam.quant import Int8Linear, load_streaming


def test_int8_linear_close_to_float_linear():
    torch.manual_seed(0)
    lin = nn.Linear(256, 128, bias=True)
    q = Int8Linear.from_linear(lin)
    assert q.qweight.dtype == torch.int8 and q.qweight.shape == (128, 256)
    x = torch.randn(4, 256)
    ref = lin(x)
    out = q(x)
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.01


def test_int8_linear_zero_row_is_safe():
    lin = nn.Linear(8, 3, bias=False)
    with torch.no_grad():
        lin.weight[1] = 0
    q = Int8Linear.from_linear(lin)
    assert torch.isfinite(q(torch.randn(2, 8))).all()


def tiny_krea():
    torch.manual_seed(0)
    m = Krea2Transformer2DModel(
        in_channels=16, num_layers=2, attention_head_dim=16, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, timestep_embed_dim=32, text_hidden_dim=32, num_text_layers=3,
        text_num_attention_heads=2, text_num_key_value_heads=2, text_intermediate_size=48,
        num_layerwise_text_blocks=1, num_refiner_text_blocks=1, axes_dims_rope=(4, 6, 6),
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    # inference mode like the loaded model: grad-enabled params pick a different kernel path (~1e-7 noise)
    return m.requires_grad_(False)


def run(m):
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        return m(
            hidden_states=torch.randn(1, 12, 16, generator=g),
            encoder_hidden_states=torch.randn(1, 5, 3, 32, generator=g),
            timestep=torch.tensor([0.4]),
            position_ids=Krea2Pipeline.prepare_position_ids(5, 3, 4, torch.device("cpu")),
            return_dict=False,
        )[0]


@pytest.fixture
def saved(tmp_path):
    m = tiny_krea()
    m.save_pretrained(tmp_path, max_shard_size="40KB")  # force several shards + index
    assert len(list(tmp_path.glob("*.safetensors"))) > 1
    return m, tmp_path


def test_streaming_load_without_quantization_is_exact(saved):
    m, path = saved
    loaded = load_streaming(Krea2Transformer2DModel, path, device="cpu", dtype=torch.float32)
    assert not any(p.is_meta for p in loaded.parameters())
    torch.testing.assert_close(run(loaded), run(m), rtol=0, atol=0)


def test_streaming_load_keeps_fp32_modules(saved):
    _, path = saved
    loaded = load_streaming(Krea2Transformer2DModel, path, device="cpu", dtype=torch.bfloat16)
    assert loaded.transformer_blocks[0].norm1.weight.dtype == torch.float32
    assert loaded.transformer_blocks[0].attn.norm_q.weight.dtype == torch.float32
    assert loaded.transformer_blocks[0].ff.up.weight.dtype == torch.bfloat16


def test_streaming_load_with_int8_blocks(saved):
    m, path = saved
    loaded = load_streaming(
        Krea2Transformer2DModel, path, device="cpu", dtype=torch.float32,
        quantize=lambda name, mod: name.startswith("transformer_blocks."),
    )
    blocks_linear = [mod for n, mod in loaded.named_modules() if n.startswith("transformer_blocks.")]
    assert any(isinstance(x, Int8Linear) for x in blocks_linear)
    assert not any(isinstance(x, nn.Linear) for x in blocks_linear)
    assert isinstance(loaded.img_in, nn.Linear)
    ref, out = run(m), run(loaded)
    assert (out - ref).norm() / ref.norm() < 0.03


def test_missing_tensor_is_an_error(saved, tmp_path):
    from safetensors.torch import load_file, save_file

    _, path = saved
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text((path / "config.json").read_text())
    state = {}
    for f in path.glob("*.safetensors"):
        state.update(load_file(f))
    state.pop("img_in.weight")
    save_file(state, broken / "diffusion_pytorch_model.safetensors")
    with pytest.raises(RuntimeError, match="img_in.weight"):
        load_streaming(Krea2Transformer2DModel, broken, device="cpu", dtype=torch.float32)


def test_cast_linears_compute_in_fp32_but_keep_bf16_storage():
    from ditdaam.quant import CastLinear, cast_linears

    torch.manual_seed(0)
    seq = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8)).to(torch.bfloat16)
    ref_fp32 = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8))
    ref_fp32.load_state_dict({k: v.float() for k, v in seq.state_dict().items()})
    n = cast_linears(seq, lambda name, m: True, torch.float32)
    assert n == 2 and all(isinstance(m, CastLinear) for m in (seq[0], seq[2]))
    assert seq[0].weight.dtype == torch.bfloat16  # storage unchanged; callers reading .weight.dtype still see bf16
    x = torch.randn(4, 64).to(torch.bfloat16)
    out = seq(x)
    assert out.dtype == torch.bfloat16
    # each matmul runs on exact fp32 copies of the bf16 inputs/weights, so it is closer to fp32 than bf16 maths
    exact = ref_fp32(x.float())
    plain_bf16 = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8)).to(torch.bfloat16)
    plain_bf16.load_state_dict(seq.state_dict())
    assert (out.float() - exact).abs().max() <= (plain_bf16(x).float() - exact).abs().max() + 1e-6


def test_int8_linear_follows_input_dtype_and_optional_compute_dtype():
    torch.manual_seed(0)
    lin = nn.Linear(64, 16)
    q = Int8Linear.from_linear(lin)
    x = torch.randn(3, 64)
    assert q(x).dtype == torch.float32
    q.compute_dtype = torch.bfloat16
    out = q(x)
    assert out.dtype == torch.float32  # result returned in the input dtype
    c = torch.bfloat16
    expected = (torch.nn.functional.linear(x.to(c), q.qweight.to(c)) * q.scale.to(c) + q.bias.to(c)).float()
    assert torch.equal(out, expected)
    assert not torch.equal(out, Int8Linear.from_linear(lin)(x))


def test_krea_fp32_compute_with_bf16_storage_matches_fp32_model(tmp_path):
    from ditdaam.quant import cast_linears

    m = tiny_krea()
    m.save_pretrained(tmp_path)
    mixed = load_streaming(Krea2Transformer2DModel, tmp_path, device="cpu", dtype=torch.bfloat16)
    cast_linears(mixed, lambda n, mod: True, torch.float32)
    assert all(type(mod) is not nn.Linear for mod in mixed.modules())
    g = torch.Generator().manual_seed(3)
    from diffusers import Krea2Pipeline
    with torch.no_grad():
        out = mixed(hidden_states=torch.randn(1, 12, 16, generator=g),
                    encoder_hidden_states=torch.randn(1, 5, 3, 32, generator=g),
                    timestep=torch.tensor([0.4]),
                    position_ids=Krea2Pipeline.prepare_position_ids(5, 3, 4, torch.device("cpu")),
                    return_dict=False)[0]
    assert out.dtype == torch.float32
    ref = run(m)  # fp32 weights; difference = bf16 rounding of the stored weights only
    assert (out - ref).norm() / ref.norm() < 0.03
