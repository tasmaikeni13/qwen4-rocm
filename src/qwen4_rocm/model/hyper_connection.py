"""4-stream rank-256 Hyper-Connection gated residuals for Qwen4."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Qwen4TextConfig
from .norms import Qwen4RMSNorm


def gated_residual_pre_reference(
    hyper_input: torch.Tensor,
    hc_norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-PyTorch Hyper-Connection read and injection-weight computation.

    Given ``hyper_input`` of shape ``[..., hc_count * hidden_size]``:
    1. Per-stream RMSNorm with zero-centered affine weight ``(1 + w)``.
    2. Low-rank bottleneck projection ``silu((x_norm @ W_down^T) / hc_count)``.
    3. Per-stream, per-channel read weights ``sigmoid(lowrank @ W_up^T)`` and mean mix
       across the ``hc_count`` streams to form the block input ``[..., hidden_size]``.
    4. Optional per-stream write weights ``2 * sigmoid((x_norm @ W_inject^T) / hc_count)``
       returned for adding the block's output back into all ``hc_count`` streams.
    """
    orig_dtype = hyper_input.dtype
    x_fp32 = hyper_input.float()
    grouped = x_fp32.unflatten(-1, (hc_count, hidden_size))
    inv_rms = torch.rsqrt(grouped.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_normed = ((grouped * inv_rms).flatten(-2) * (1.0 + hc_norm_weight.float())).to(orig_dtype)

    lowrank = F.silu(F.linear(x_normed, w_down) / hc_count)
    mix_gates = torch.sigmoid(F.linear(lowrank, w_up)).unflatten(-1, (hc_count, hidden_size))
    mixed_input = (mix_gates * x_normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)

    if w_inject is None:
        return mixed_input, None
    injection_weights = 2.0 * torch.sigmoid(F.linear(x_normed, w_inject) / hc_count)
    return mixed_input, injection_weights


def gated_residual_combine_reference(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
) -> torch.Tensor:
    """Broadcast ``block_output`` into all ``hc_count`` streams scaled by ``injection_weights``."""
    injection = block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


class GatedResidual(nn.Module):
    """Hyper-Connection stream reader/writer and final stream collapse module.

    When ``use_combine=True`` (used before every attention/GDN and MoE sub-block),
    ``forward`` returns ``(mixed_input, hyper_input, injection_weights)`` so the
    sub-block consumes ``mixed_input`` and ``combine()`` adds its output back into
    all 4 streams. When ``use_combine=False`` (the final ``hyper_connection_mixer``
    before the LM head), ``forward`` directly returns the collapsed ``[B, T, H]`` tensor.
    """

    def __init__(self, config: Qwen4TextConfig, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_lowrank = config.hc_lowrank
        self.eps = config.rms_norm_eps
        self.use_combine = use_combine
        self.use_fused_hip = False

        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=self.eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, self.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(self.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None
        )

    def forward(
        self, hyper_input: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"Expected trailing dim {self.hc_count * self.hidden_size}, got {hyper_input.shape[-1]}."
            )

        if self.use_fused_hip and hyper_input.is_cuda:
            from ..ops.hyper_connection import fused_hc_pre

            mixed, inj = fused_hc_pre(
                hyper_input,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.block_inject_weight.weight if self.block_inject_weight is not None else None,
                self.hc_count,
                self.hidden_size,
                self.eps,
            )
            if not self.use_combine:
                return mixed
            return mixed, hyper_input, inj

        hyper_normed = self.hc_norm(hyper_input)
        mix_lowrank = F.silu(self.input_mix_weight_down(hyper_normed) / self.hc_count)
        mix_weights = torch.sigmoid(self.input_mix_weight_up(mix_lowrank)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        mixed_input = (
            mix_weights * hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        ).mean(dim=-2)

        if self.block_inject_weight is None:
            return mixed_input

        injection_weights = 2.0 * torch.sigmoid(self.block_inject_weight(hyper_normed) / self.hc_count)
        return mixed_input, hyper_input, injection_weights

    def combine(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_fused_hip and hyper_input.is_cuda:
            from ..ops.hyper_connection import fused_hc_combine

            return fused_hc_combine(hyper_input, block_output, injection_weights)
        return gated_residual_combine_reference(hyper_input, block_output, injection_weights)
