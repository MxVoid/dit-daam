"""Load one tensor at a time. Int8 weights use a separate scale for each output row."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn


class Int8Linear(nn.Module):
    compute_dtype: torch.dtype | None = None  # None: multiply in the input's dtype

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("scale", torch.empty(out_features, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, device=device), requires_grad=False) if bias else None

    @torch.no_grad()
    def set_weight(self, weight: torch.Tensor) -> None:
        w = weight.float()
        scale = w.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        self.qweight = (w / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
        self.scale = scale
        del w

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> Int8Linear:
        q = cls(linear.in_features, linear.out_features, linear.bias is not None, device=linear.weight.device)
        q.set_weight(linear.weight)
        if linear.bias is not None:
            q.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.compute_dtype or x.dtype
        y = F.linear(x.to(c), self.qweight.to(c)) * self.scale.to(c)
        if self.bias is not None:
            y = y + self.bias.to(c)
        return y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def _keeps_fp32(name: str, keep: list[str] | None) -> bool:
    return bool(keep) and any(part in keep for part in name.split("."))


def load_streaming(
    model_cls,
    weights_dir: str | Path,
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.bfloat16,
    quantize: Callable[[str, nn.Module], bool] | None = None,
    placement: Callable[[str], str | torch.device] | None = None,
    source: Iterable[tuple[str, Callable[[], torch.Tensor]]] | None = None,
) -> nn.Module:
    """Build on the meta device to avoid allocating a second copy of the model. A custom
    source supplies lazy tensor loaders while the folder still provides the config."""
    place = placement or (lambda key: device)
    weights_dir = Path(weights_dir)
    config = model_cls.load_config(weights_dir)
    with torch.device("meta"):
        model = model_cls.from_config(config)
    keep = getattr(model, "_keep_in_fp32_modules", None)

    if quantize is not None:
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear) and quantize(name, module):
                parent_name, _, child = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                with torch.device("meta"):
                    setattr(parent, child, Int8Linear(module.in_features, module.out_features, module.bias is not None))

    if source is None:
        files = sorted(weights_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {weights_dir}")
        source = _folder_tensors(files)
    expected = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    for name, module in model.named_modules():
        if isinstance(module, Int8Linear):
            expected -= {f"{name}.qweight", f"{name}.scale"}
            expected.add(f"{name}.weight")
    seen: set[str] = set()
    unexpected: list[str] = []

    for key, get in source:
        if key not in expected:
            unexpected.append(key)
            continue
        module_name, _, attr = key.rpartition(".")
        module = model.get_submodule(module_name) if module_name else model
        tensor = get()
        dev = place(key)
        if isinstance(module, Int8Linear) and attr == "weight":
            module.set_weight(tensor.to(dev))
        elif attr in module._parameters:
            target = torch.float32 if _keeps_fp32(key, keep) else dtype
            value = tensor.to(dev, target) if tensor.is_floating_point() else tensor.to(dev)
            module._parameters[attr] = nn.Parameter(value, requires_grad=False)
        else:
            current = module._buffers[attr]
            module._buffers[attr] = tensor.to(dev, current.dtype)
        del tensor
        seen.add(key)

    missing = sorted(expected - seen)
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing[:20]} unexpected={unexpected[:20]}")
    # tensors created at init rather than loaded (e.g. derived buffers) follow their module's placement
    for name, module in model.named_modules():
        for slot in ("_parameters", "_buffers"):
            for attr, t in getattr(module, slot).items():
                if t is not None and not t.is_meta:
                    key = f"{name}.{attr}" if name else attr
                    if key not in seen and not (isinstance(module, Int8Linear) and attr in ("qweight", "scale")):
                        getattr(module, slot)[attr] = t.to(place(key))
    still_meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if still_meta:
        raise RuntimeError(f"tensors left on the meta device: {still_meta[:20]}")
    return model.eval().requires_grad_(False)


def _folder_tensors(files: list[Path]) -> Iterator[tuple[str, Callable[[], torch.Tensor]]]:
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            keys = sf.keys()
            for key in keys:
                yield key, (lambda key=key: sf.get_tensor(key))


class CastLinear(nn.Linear):
    """``nn.Linear`` that keeps its stored dtype but multiplies in ``compute_dtype`` (ComfyUI's "manual
    cast"). Code that reads ``layer.weight.dtype`` to pick its activation dtype (MOSS does) still sees
    the storage dtype. On GPUs without fast bf16 maths, bf16 storage + fp32 compute is ~3x faster."""

    compute_dtype: torch.dtype = torch.float32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.compute_dtype
        bias = None if self.bias is None else self.bias.to(c)
        return F.linear(x.to(c), self.weight.to(c), bias).to(x.dtype)


def cast_linears(model: nn.Module, select: Callable[[str, nn.Module], bool], compute_dtype: torch.dtype) -> int:
    n = 0
    for name, module in model.named_modules():
        if type(module) is nn.Linear and select(name, module):
            module.__class__ = CastLinear
            module.compute_dtype = compute_dtype
            n += 1
    return n
