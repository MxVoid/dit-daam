"""Generate reference tensors with ComfyUI's Python. Pass the ComfyUI folder and output path."""
import sys
from types import SimpleNamespace

comfy_root, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, comfy_root)
sys.dont_write_bytecode = True

import comfy.k_diffusion.sampling as ks
import comfy.lora
import comfy.model_sampling as ms_mod
import comfy.samplers
import torch


class FluxConst(ms_mod.ModelSamplingFlux, ms_mod.CONST):
    pass


ms = FluxConst()  # shift 1.15, the Krea 2 setting (comfy/supported_models.py)
fx = {"sigmas": {n: comfy.samplers.simple_scheduler(ms, n) for n in (8, 10, 28)}}


def toy(x, sigma, **kw):  # any deterministic denoiser works for a solver check
    s = sigma.view(-1, 1, 1, 1)
    return torch.tanh(x) * (1 - s) + 0.1 * x * s


model = toy
model.inner_model = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda name: ms))
x0 = torch.randn((1, 16, 8, 6), generator=torch.Generator().manual_seed(7))
traj = []
sig = comfy.samplers.simple_scheduler(ms, 28)
out = ks.sample_er_sde(model, x0.clone(), sig, extra_args={"seed": 42},
                       callback=lambda d: traj.append(d["x"].clone()))
fx["er_sde"] = {"x0": x0, "sigmas": sig, "seed": 42, "out": out, "traj": torch.stack(traj)}

# LoRA formats found in published Krea 2 LoRAs: kohya (lora_unet_ underscores + alpha), PEFT A/B (no alpha), LoKr w1/w2
g = torch.Generator().manual_seed(3)
r = lambda *s: torch.randn(s, generator=g).to(torch.bfloat16)
lora_a = {
    "lora_unet_blocks_0_attn_wq.lora_down.weight": r(4, 12),
    "lora_unet_blocks_0_attn_wq.lora_up.weight": r(8, 4),
    "lora_unet_blocks_0_attn_wq.alpha": torch.tensor(2.0, dtype=torch.bfloat16),
    "diffusion_model.blocks.0.attn.wk.lora_A.weight": r(3, 12),
    "diffusion_model.blocks.0.attn.wk.lora_B.weight": r(8, 3),
}
lora_b = {
    "diffusion_model.blocks.0.attn.wq.lokr_w1": r(2, 2),
    "diffusion_model.blocks.0.attn.wq.lokr_w2": r(4, 6),
    "diffusion_model.blocks.0.attn.wq.alpha": torch.tensor(5.0, dtype=torch.bfloat16),
    "diffusion_model.blocks.0.attn.wk.lokr_w1": r(2, 3),
    "diffusion_model.blocks.0.attn.wk.lokr_w2": r(4, 4),
    "diffusion_model.blocks.0.attn.wk.alpha": torch.tensor(9.0, dtype=torch.bfloat16),
}
to_load = {
    "lora_unet_blocks_0_attn_wq": "diffusion_model.blocks.0.attn.wq.weight",
    "diffusion_model.blocks.0.attn.wq": "diffusion_model.blocks.0.attn.wq.weight",
    "diffusion_model.blocks.0.attn.wk": "diffusion_model.blocks.0.attn.wk.weight",
}
base = {k: torch.randn((8, 12), generator=g) for k in set(to_load.values())}
pa = comfy.lora.load_lora(lora_a, to_load)
pb = comfy.lora.load_lora(lora_b, to_load)
strengths = (0.4, 1.9)
merged = {}
for key, w in base.items():
    patches = []
    if key in pa:
        patches.append((strengths[0], pa[key], 1.0, None, None))
    if key in pb:
        patches.append((strengths[1], pb[key], 1.0, None, None))
    merged[key] = comfy.lora.calculate_weight(patches, w.clone().float(), key)
fx["lora"] = {"a": lora_a, "b": lora_b, "strengths": strengths, "base": base, "merged": merged}
torch.save(fx, out_path)
print("saved", out_path, {k: list(v) if isinstance(v, dict) else None for k, v in fx.items()})
