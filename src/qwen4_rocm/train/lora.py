"""Minimal, zero-overhead LoRA adapters for Qwen4 linear projections."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen ``nn.Linear`` layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 32.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return out + delta


def apply_lora(
    model: nn.Module,
    target_suffixes: list[str] | tuple[str, ...],
    *,
    rank: int = 8,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> list[str]:
    """Freeze base parameters and wrap matching ``nn.Linear`` submodules with ``LoRALinear``."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: list[str] = []
    # Collect target parents first to avoid mutating module dict during traversal
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(full_name.endswith(sfx) or sfx in full_name for sfx in target_suffixes):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, attr, full_name, mod))

    for parent, attr, full_name, lin in targets:
        setattr(parent, attr, LoRALinear(lin, rank=rank, alpha=alpha, dropout=dropout))
        wrapped.append(full_name)

    return wrapped


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only trainable LoRA weights for compact checkpoint saving."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
