"""The ComfyUI ports must reproduce ComfyUI's own outputs (fixtures made by scripts/comfy_ref/make_fixtures.py)."""

from pathlib import Path

import pytest
import torch

from ditdaam.comfy_sampling import ErSdeScheduler, comfy_noise_sampler, simple_sigmas

FX = torch.load(Path(__file__).parent / "fixtures" / "comfy_fixtures.pt")


@pytest.mark.parametrize("steps", [8, 10, 28])
def test_simple_sigmas_match_comfyui(steps):
    assert torch.equal(simple_sigmas(steps, shift=1.15), FX["sigmas"][steps])


def toy(x, sigma):  # same toy denoiser as the fixture script
    return torch.tanh(x) * (1 - sigma) + 0.1 * x * sigma


def run_scheduler(x, seed, steps=28):
    sched = ErSdeScheduler(simple_sigmas(steps, 1.15))
    sched.noise_sampler = comfy_noise_sampler(x.shape, x.device, seed)
    sched.set_timesteps(sigmas=[1.0] * steps, device=x.device, mu=0.9)  # what Krea2Pipeline passes: ignored
    traj = []
    for t in sched.timesteps:
        traj.append(x.clone())
        sigma = t / sched.config.num_train_timesteps  # what Krea2Pipeline feeds the transformer
        v = (x - toy(x, sigma)) / sigma  # flow-matching velocity whose denoised estimate is toy()
        x = sched.step(v, t, x, return_dict=False)[0]
    return x, torch.stack(traj)


def test_er_sde_reproduces_comfyui_trajectory():
    ref = FX["er_sde"]
    out, traj = run_scheduler(ref["x0"].clone(), ref["seed"])
    assert torch.allclose(traj, ref["traj"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out, ref["out"], atol=1e-5, rtol=1e-5)


def test_er_sde_first_model_call_uses_offset_sigma():
    sched = ErSdeScheduler(simple_sigmas(28, 1.15))
    sched.set_timesteps(device="cpu")
    first = float(sched.timesteps[0] / sched.config.num_train_timesteps)
    assert 0.9998 < first < 1.0  # ComfyUI moves sigma 1.0 off the logSNR singularity


def test_er_sde_noise_depends_on_seed():
    ref = FX["er_sde"]
    out_a, _ = run_scheduler(ref["x0"].clone(), 1)
    out_b, _ = run_scheduler(ref["x0"].clone(), 2)
    assert not torch.allclose(out_a, out_b)


def test_noise_sampler_packs_comfy_shaped_noise():
    g = torch.Generator().manual_seed(5 + 1)  # ComfyUI adds 1 to the seed for CPU noise
    expected = torch.randn((1, 16, 4, 6), generator=g).reshape(1, -1)
    sample = comfy_noise_sampler((1, 16, 4, 6), "cpu", 5, pack=lambda n: n.reshape(1, -1))
    assert torch.equal(sample(), expected)
