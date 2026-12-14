"""Normalization layers used across Qwen4 decoder, Hyper-Connections, and GDN."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Qwen4RMSNorm(nn.Module):
    """Zero-centered RMSNorm computing ``x * rsqrt(mean(x^2) + eps) * (1 + weight)``.

    Unlike Llama-style RMSNorm (initialized to ones and multiplied directly),
    Qwen4 parameterizes its affine weight around zero so weight decay pulls
    unused perturbations toward identity. When ``group_size`` is set (for
    example ``hidden_size`` inside a 4-stream Hyper-Connection), RMS statistics
    are computed independently per group while still maintaining a full
    per-channel affine weight.
    """

    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size}).")
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.eps = eps
        # Zero-initialized so (1 + weight) starts at exact 1.0
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        if self.group_size is not None:
            # Reshape into [..., num_groups, group_size] so each HC stream normalizes independently
            grouped = x_fp32.unflatten(-1, (-1, self.group_size))
            inv_rms = torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = (grouped * inv_rms).flatten(-2)
        else:
            inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = x_fp32 * inv_rms

        # Multiply in fp32 before casting back to activation dtype (matches Qwen4 HF reference)
        out = normed * (1.0 + self.weight.float())
        return out.to(x.dtype)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, group_size={self.group_size}, eps={self.eps}"


class Qwen4RMSNormGated(nn.Module):
    """Standard 1-centered RMSNorm followed by a multiplicative SiLU/sigmoid gate.

    Used at the output of Gated DeltaNet heads before ``out_proj``. Note that
    here ``weight`` is initialized to ones (not zero-centered) and the gate
    activation is evaluated in fp32 matching ``flash-linear-attention`` and HF.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "silu") -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Normalize in fp32, cast scaled norm back to input_dtype, then gate in fp32
        normed = self.weight * (x * inv_rms).to(input_dtype)
        gate_fp32 = gate.float()
        if self.activation == "silu":
            gated = normed * F.silu(gate_fp32)
        elif self.activation == "sigmoid":
            gated = normed * torch.sigmoid(gate_fp32)
        else:
            raise ValueError(f"Unsupported RMSNormGated activation: {self.activation!r}")
        return gated.to(input_dtype)
