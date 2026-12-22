"""Apply LoRAs to dequantised fp32 weights before converting the original Krea keys to Diffusers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from diffusers.loaders.single_file_utils import (
    convert_krea2_transformer_checkpoint_to_diffusers,
)
from safetensors import safe_open

from ..lora import LoraChain

FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)


def _convert(key: str, value: torch.Tensor) -> tuple[str, torch.Tensor]:
    ((new_key, new_value),) = convert_krea2_transformer_checkpoint_to_diffusers({key: value}).items()
    return new_key, new_value


def diffusers_key(key: str) -> str:
    return _convert(key, torch.empty(6, device="meta"))[0]


def raw_fp8_module_names(path: str | Path) -> set[str]:
    """Linear modules of the file in original names (what LoRA files point at)."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        return {k[: -len(".weight")] for k in keys if k.endswith(".weight")}


def raw_fp8_tensors(
    path: str | Path, loras: LoraChain | None = None, work_device: str | torch.device = "cpu"
) -> Iterator[tuple[str, Callable[[], torch.Tensor]]]:
    """``(diffusers_key, thunk)`` per tensor; the thunk reads, dequantises and merges on ``work_device``."""
    f = safe_open(str(path), framework="pt", device="cpu")
    keys = list(f.keys())
    names = set(keys)
    for key in keys:
        if key.endswith(".weight_scale"):
            continue

        def thunk(key: str = key) -> torch.Tensor:
            t = f.get_tensor(key)
            module = key[: -len(".weight")] if key.endswith(".weight") else None
            if t.dtype in FP8:
                if f"{key}_scale" not in names:
                    raise RuntimeError(f"{key} is fp8 without a weight_scale")
                scale = f.get_tensor(f"{key}_scale").to(work_device, torch.float32)
                t = t.to(work_device).to(torch.float32) * scale
            if loras is not None and module in loras.modules:
                t = loras.apply(module, t.to(work_device, torch.float32))
            bias_of = key[: -len(".bias")] if key.endswith(".bias") else None
            if loras is not None and bias_of in loras.bias_modules:
                t = loras.apply_bias(bias_of, t.to(work_device, torch.float32))
            return _convert(key, t)[1]

        yield diffusers_key(key), thunk
