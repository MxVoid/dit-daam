import pytest
import torch
from diffusers import Krea2Transformer2DModel
from test_quant import run, tiny_krea

from ditdaam.offload import BlockOffloader
from ditdaam.quant import load_streaming

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second device (MPS)")


@mps
def test_offloaded_blocks_give_identical_output_and_return_to_cpu(tmp_path):
    m = tiny_krea()
    m.save_pretrained(tmp_path)
    quant = lambda n, mod: n.startswith("transformer_blocks.")
    ref = load_streaming(Krea2Transformer2DModel, tmp_path, device="mps", dtype=torch.float32, quantize=quant)
    cpu_blocks = {"transformer_blocks.1"}
    place = lambda key: "cpu" if any(key.startswith(b + ".") for b in cpu_blocks) else "mps"
    off = load_streaming(Krea2Transformer2DModel, tmp_path, device="mps", dtype=torch.float32, quantize=quant,
                         placement=place)
    assert off.transformer_blocks[1].attn.to_q.qweight.device.type == "cpu"
    assert off.transformer_blocks[0].attn.to_q.qweight.device.type == "mps"

    def run_on(model):
        g = torch.Generator().manual_seed(3)
        from diffusers import Krea2Pipeline
        with torch.no_grad():
            return model(
                hidden_states=torch.randn(1, 12, 16, generator=g).to("mps"),
                encoder_hidden_states=torch.randn(1, 5, 3, 32, generator=g).to("mps"),
                timestep=torch.tensor([0.4], device="mps"),
                position_ids=Krea2Pipeline.prepare_position_ids(5, 3, 4, torch.device("mps")),
                return_dict=False,
            )[0].cpu()

    with BlockOffloader([off.transformer_blocks[1]], "mps"):
        out = run_on(off)
        assert off.transformer_blocks[1].attn.to_q.qweight.device.type == "cpu"  # back after the block ran
    torch.testing.assert_close(out, run_on(ref))


def test_offloader_hooks_are_removed():
    m = tiny_krea()
    blocks = list(m.transformer_blocks)
    with BlockOffloader(blocks, "cpu"):
        assert all(b._forward_pre_hooks for b in blocks)
        run(m)
    assert not any(b._forward_pre_hooks or b._forward_hooks for b in blocks)
