"""Tiny random-weight ComfyUI models, built through ComfyUI's own model configs."""

import torch


def init_(module, seed=0):
    g = torch.Generator().manual_seed(seed)
    for m in module.modules():
        norm = "RMSNorm" in type(m).__name__
        for name, p in m.named_parameters(recurse=False):
            if norm:
                p.data = torch.zeros(p.shape) if name == "scale" else torch.ones(p.shape)
            else:
                p.data = torch.randn(p.shape, generator=g) * 0.05
    return module


def patcher(config_cls, unet):
    import comfy.model_patcher

    model = config_cls(unet).get_model({}, "", torch.device("cpu"))
    init_(model.diffusion_model)
    return comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def krea2():
    """3 blocks, 6 query / 2 key heads, patch 2, text features 3 layers x 32."""
    import comfy.supported_models

    return patcher(comfy.supported_models.Krea2, {
        "image_model": "krea2", "features": 96, "tdim": 32, "txtdim": 32, "heads": 6, "kvheads": 2, "multiplier": 2, "layers": 3,
        "patch": 2, "channels": 16, "txtlayers": 3, "txtheads": 4, "txtkvheads": 4})


def moss():
    """3 blocks, 4 heads, patch 1, text dim 32."""
    import comfy.supported_models

    return patcher(comfy.supported_models.MOSSImage, {
        "image_model": "moss_image", "dim": 96, "ffn_dim": 128, "num_heads": 4, "num_layers": 3, "text_dim": 32, "latent_channels": 128})


def sample(model, latent_shape, pos, neg, steps=3, cfg=2.0):
    import comfy.sample

    g = torch.Generator().manual_seed(0)
    noise = torch.randn(latent_shape, generator=g)
    return comfy.sample.sample(model, noise, steps, cfg, "euler", "simple", [[pos, {}]], [[neg, {}]],
                               torch.zeros(latent_shape), seed=0, disable_pbar=True)
