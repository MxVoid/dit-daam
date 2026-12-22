"""Keep CPU tensors as the originals. Drop GPU copies as soon as the block finishes."""

from __future__ import annotations

import torch
from torch import nn


class BlockOffloader:
    def __init__(self, blocks: list[nn.Module], device: str | torch.device) -> None:
        self.blocks = list(blocks)
        self.device = torch.device(device)
        self._handles: list = []
        self._cpu: dict[int, list[tuple[nn.Module, str, str, torch.Tensor]]] = {}

    @staticmethod
    def _slots(block: nn.Module):
        for module in block.modules():
            for name, p in module._parameters.items():
                if p is not None:
                    yield module, "_parameters", name, p
            for name, b in module._buffers.items():
                if b is not None:
                    yield module, "_buffers", name, b

    def _pre(self, block, args):
        for module, kind, name, t in self._cpu[id(block)]:
            moved = t.to(self.device, non_blocking=False)
            getattr(module, kind)[name] = nn.Parameter(moved, requires_grad=False) if kind == "_parameters" else moved

    def _post(self, block, args, output):
        for module, kind, name, t in self._cpu[id(block)]:
            getattr(module, kind)[name] = t

    def __enter__(self):
        for block in self.blocks:
            self._cpu[id(block)] = [(m, k, n, t) for m, k, n, t in self._slots(block)]
            self._handles.append(block.register_forward_pre_hook(self._pre))
            self._handles.append(block.register_forward_hook(self._post))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for block in self.blocks:
            for module, kind, name, t in self._cpu.get(id(block), []):
                getattr(module, kind)[name] = t
        self._cpu.clear()
        return False
