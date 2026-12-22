"""Match ComfyUI's simple schedule and ER-SDE solver. Krea 2 uses a fixed shift of 1.15
instead of the size-dependent shift in Diffusers."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace

import torch
from diffusers.configuration_utils import FrozenDict

TIMESTEPS = 10000  # ComfyUI ModelSamplingFlux table size


def flux_time_shift(mu: float, sigma: float, t):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def simple_sigmas(steps: int, shift: float = 1.15) -> torch.Tensor:
    """``steps`` sigmas from 1.0 down, then 0.0; float32, bit-identical to ComfyUI."""
    table = flux_time_shift(shift, 1.0, torch.arange(1, TIMESTEPS + 1, 1) / TIMESTEPS)
    ss = len(table) / steps
    return torch.FloatTensor([float(table[-(1 + int(x * ss))]) for x in range(steps)] + [0.0])


def comfy_noise_sampler(shape, device, seed: int, pack: Callable | None = None, dtype=torch.float32):
    """Noise for each ``er_sde`` step, as ComfyUI draws it: one generator on the latent's device seeded with
    ``seed`` (``seed + 1`` on CPU), ``randn`` in ComfyUI's latent shape ``(1, 16, H/8, W/8)``. ``pack`` turns
    it into the pipeline's latent layout."""
    device = torch.device(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1 if device.type == "cpu" else seed)

    def sample() -> torch.Tensor:
        noise = torch.randn(tuple(shape), dtype=dtype, device=device, generator=gen)
        return pack(noise) if pack is not None else noise

    return sample


def _noise_scaler(x):
    return x * ((x**0.3).exp() + 10.0)


class ErSdeScheduler:
    """Drop-in for the pipeline's scheduler. ``timesteps`` are the sigmas themselves
    (``config.num_train_timesteps == 1``) so the transformer sees exactly the sigma ComfyUI passes; the
    pipeline's own sigmas and ``mu`` are ignored. Set ``noise_sampler`` before sampling."""

    order = 1

    def __init__(self, sigmas: torch.Tensor, shift: float = 1.15, s_noise: float = 1.0, max_stage: int = 3):
        self.base_sigmas = sigmas.float()
        self.shift = shift
        self.s_noise = s_noise
        self.max_stage = max_stage
        self.noise_sampler: Callable[[], torch.Tensor] | None = None
        self.config = FrozenDict(num_train_timesteps=1)
        self.set_timesteps()

    def set_begin_index(self, begin_index: int = 0) -> None:
        self.begin_index = begin_index

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, **kwargs) -> None:
        s = self.base_sigmas.clone()
        if s[0] >= 1:  # offset_first_sigma_for_snr: percent_to_sigma(1e-4)
            s[0] = flux_time_shift(self.shift, 1.0, 1.0 - 1e-4)
        self.sigmas = s.to(device) if device is not None else s
        self.timesteps = self.sigmas[:-1]
        self.er_lambdas = self.sigmas.logit().exp()  # sigma_t / alpha_t, as ComfyUI computes it
        self._step = 0
        self._old_denoised = None
        self._old_denoised_d = None

    @torch.no_grad()
    def step(self, model_output, timestep, sample, return_dict: bool = False, **kwargs):
        i = self._step
        dev = sample.device
        sigmas, lam = self.sigmas.to(dev), self.er_lambdas.to(dev)
        denoised = sample - model_output * sigmas[i]  # CONST.calculate_denoised
        stage_used = min(self.max_stage, i + 1)
        if sigmas[i + 1] == 0:
            x = denoised
        else:
            lam_s, lam_t = lam[i], lam[i + 1]
            alpha_s = sigmas[i] / lam_s
            alpha_t = sigmas[i + 1] / lam_t
            r_alpha = alpha_t / alpha_s
            r = _noise_scaler(lam_t) / _noise_scaler(lam_s)
            x = r_alpha * r * sample + alpha_t * (1 - r) * denoised  # stage 1
            if stage_used >= 2:
                n_points = 200.0
                dt = lam_t - lam_s
                step_size = -dt / n_points
                pos = lam_t + torch.arange(0, n_points, dtype=torch.float32, device=dev) * step_size
                scaled = _noise_scaler(pos)
                s = torch.sum(1 / scaled) * step_size
                denoised_d = (denoised - self._old_denoised) / (lam_s - lam[i - 1])
                x = x + alpha_t * (dt + s * _noise_scaler(lam_t)) * denoised_d
                if stage_used >= 3:
                    s_u = torch.sum((pos - lam_s) / scaled) * step_size
                    denoised_u = (denoised_d - self._old_denoised_d) / ((lam_s - lam[i - 2]) / 2)
                    x = x + alpha_t * ((dt**2) / 2 + s_u * _noise_scaler(lam_t)) * denoised_u
                self._old_denoised_d = denoised_d
            if self.s_noise > 0:
                if self.noise_sampler is None:
                    raise RuntimeError("ErSdeScheduler.noise_sampler is not set")
                spread = (lam_t**2 - lam_s**2 * r**2).sqrt().nan_to_num(nan=0.0)
                x = x + alpha_t * self.noise_sampler() * self.s_noise * spread
        self._old_denoised = denoised
        self._step += 1
        return SimpleNamespace(prev_sample=x) if return_dict else (x,)


def install_er_sde(pipe, steps: int, height: int, width: int, seed: int, device, shift: float = 1.15) -> ErSdeScheduler:
    channels = pipe.transformer.config.in_channels // pipe.patch_size**2
    h, w = height // pipe.vae_scale_factor, width // pipe.vae_scale_factor
    sched = ErSdeScheduler(simple_sigmas(steps, shift), shift)
    sched.noise_sampler = comfy_noise_sampler(
        (1, channels, h, w), device, seed, pack=lambda n: pipe._pack_latents(n, 1, channels, h, w)
    )
    pipe.scheduler = sched
    return sched
