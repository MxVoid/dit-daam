"""Merge in fp32 and in chain order. ComfyUI ignores alpha for full LoKr factors."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open

PREFIXES = ("model.diffusion_model.", "diffusion_model.", "base_model.model.")
SUFFIXES = {
    ".lora_up.weight": "up", ".lora_down.weight": "down", ".lora_B.weight": "up", ".lora_A.weight": "down",
    ".alpha": "alpha", ".lokr_w1": "w1", ".lokr_w2": "w2", ".diff_b": "diff_b",
}


class _FileSource:
    def __init__(self, path: Path) -> None:
        self._f = safe_open(str(path), framework="pt", device="cpu")

    def __iter__(self):
        return iter(self._f.keys())

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._f.get_tensor(key)


class LoraFile:
    """One LoRA file at one strength. ``module_names``: the base model's linear modules (original Krea names,
    no prefix, no ``.weight``). ``modules``: the ones this file changes; ``unmatched``: its module names that
    are not in the model (ComfyUI logs and skips these too)."""

    def __init__(self, source: str | Path | Mapping[str, torch.Tensor], strength: float, module_names) -> None:
        self.name = str(source) if isinstance(source, (str, Path)) else "<dict>"
        self.strength = float(strength)
        self._sd = _FileSource(Path(source)) if isinstance(source, (str, Path)) else source
        underscored = {m.replace(".", "_"): m for m in module_names}
        parts: dict[str, dict[str, str]] = {}
        for key in self._sd:
            suffix = next((s for s in SUFFIXES if key.endswith(s)), None)
            if suffix is None:
                raise ValueError(f"{self.name}: unsupported LoRA tensor {key!r}")
            parts.setdefault(key[: -len(suffix)], {})[SUFFIXES[suffix]] = key
        self._parts: dict[str, dict[str, str]] = {}
        self.unmatched: list[str] = []
        for raw, p in parts.items():
            name = raw
            for pre in PREFIXES:
                name = name.removeprefix(pre)
            if name.startswith("lora_unet_"):
                name = underscored.get(name[len("lora_unet_"):], name)
            if name not in module_names:
                self.unmatched.append(raw)
                continue
            if not ({"up", "down"} <= p.keys() or {"w1", "w2"} <= p.keys() or "diff_b" in p):
                raise ValueError(f"{self.name}: incomplete LoRA module {raw!r}: {sorted(p)}")
            self._parts[name] = p
        self.unmatched.sort()
        self.modules = {m for m, p in self._parts.items() if "up" in p or "w1" in p}
        self.bias_modules = {m for m, p in self._parts.items() if "diff_b" in p}

    def apply(self, module: str, weight: torch.Tensor) -> torch.Tensor:
        p = self._parts.get(module)
        if p is None or module not in self.modules:
            return weight
        if "up" in p:
            up = self._sd[p["up"]].to(weight.device, torch.float32)
            down = self._sd[p["down"]].to(weight.device, torch.float32)
            alpha = self._sd[p["alpha"]].item() / down.shape[0] if "alpha" in p else 1.0
            diff = torch.mm(up.flatten(start_dim=1), down.flatten(start_dim=1)).reshape(weight.shape)
        else:
            w1 = self._sd[p["w1"]].to(weight.device, torch.float32)
            w2 = self._sd[p["w2"]].to(weight.device, torch.float32)
            alpha = 1.0
            diff = torch.kron(w1, w2).reshape(weight.shape)
        weight += ((self.strength * alpha) * diff).type(weight.dtype)
        return weight

    def apply_bias(self, module: str, bias: torch.Tensor) -> torch.Tensor:
        if module not in self.bias_modules:
            return bias
        bias += self.strength * self._sd[self._parts[module]["diff_b"]].to(bias.device, bias.dtype)
        return bias


class LoraChain:
    def __init__(self, files: list[LoraFile]) -> None:
        self.files = files

    @property
    def modules(self) -> set[str]:
        return set().union(*(f.modules for f in self.files)) if self.files else set()

    @property
    def bias_modules(self) -> set[str]:
        return set().union(*(f.bias_modules for f in self.files)) if self.files else set()

    def apply(self, module: str, weight: torch.Tensor) -> torch.Tensor:
        for f in self.files:
            weight = f.apply(module, weight)
        return weight

    def apply_bias(self, module: str, bias: torch.Tensor) -> torch.Tensor:
        for f in self.files:
            bias = f.apply_bias(module, bias)
        return bias
