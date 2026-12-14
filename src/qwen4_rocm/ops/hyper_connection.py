"""Autograd wrappers for fused 4-stream Hyper-Connection kernels with PyTorch fallback."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .hip_loader import load_hip_kernels


class _FusedHCCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        hip_mod = load_hip_kernels()
        ctx.save_for_backward(block_output, injection_weights)
        if hip_mod is not None and hasattr(hip_mod, "hc_combine_fwd") and hyper_input.is_cuda:
            return hip_mod.hc_combine_fwd(
                hyper_input.contiguous(), block_output.contiguous(), injection_weights.contiguous()
            )
        return hyper_input + (block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)).flatten(-2)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        block_output, injection_weights = ctx.saved_tensors
        hip_mod = load_hip_kernels()
        if hip_mod is not None and hasattr(hip_mod, "hc_combine_bwd") and grad_out.is_cuda:
            grad_block, grad_inj = hip_mod.hc_combine_bwd(
                grad_out.contiguous(), block_output.contiguous(), injection_weights.contiguous()
            )
            return grad_out, grad_block, grad_inj

        hc_count = injection_weights.shape[-1]
        hidden = block_output.shape[-1]
        g_view = grad_out.unflatten(-1, (hc_count, hidden))
        grad_block = (g_view * injection_weights.unsqueeze(-1)).sum(dim=-2)
        grad_inj = (g_view * block_output.unsqueeze(-2)).sum(dim=-1)
        return grad_out, grad_block, grad_inj


class _FusedHCGroupedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        hc_count: int,
        hidden_size: int,
        eps: float,
    ) -> torch.Tensor:
        hip_mod = load_hip_kernels()
        if hip_mod is not None and hasattr(hip_mod, "hc_grouped_rmsnorm_fwd") and x.is_cuda:
            out, inv_rms = hip_mod.hc_grouped_rmsnorm_fwd(
                x.contiguous(), weight.contiguous(), hc_count, hidden_size, eps
            )
            ctx.save_for_backward(x, weight, inv_rms)
            ctx.hc_count = hc_count
            ctx.hidden_size = hidden_size
            return out

        orig_dtype = x.dtype
        xf = x.float().unflatten(-1, (hc_count, hidden_size))
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = ((xf * inv_rms).flatten(-2) * (1.0 + weight.float())).to(orig_dtype)
        ctx.save_for_backward(x, weight, inv_rms.squeeze(-1))
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        return normed

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x, weight, inv_rms = ctx.saved_tensors
        hip_mod = load_hip_kernels()
        if hip_mod is not None and hasattr(hip_mod, "hc_grouped_rmsnorm_bwd") and grad_out.is_cuda:
            gx, gw = hip_mod.hc_grouped_rmsnorm_bwd(
                grad_out.contiguous(),
                x.contiguous(),
                weight.contiguous(),
                inv_rms.contiguous(),
                ctx.hc_count,
                ctx.hidden_size,
            )
            return gx, gw, None, None, None

        hc, h = ctx.hc_count, ctx.hidden_size
        xf = x.float().unflatten(-1, (hc, h))
        gf = grad_out.float().unflatten(-1, (hc, h))
        wf = (1.0 + weight.float()).view(hc, h)
        inv = inv_rms.unsqueeze(-1)
        x_hat = xf * inv
        gw = (gf * x_hat).reshape(-1, hc * h).sum(dim=0).to(weight.dtype)
        g_hat = gf * wf
        dot_mean = (g_hat * x_hat).mean(dim=-1, keepdim=True)
        gx = (inv * (g_hat - x_hat * dot_mean)).flatten(-2).to(x.dtype)
        return gx, gw, None, None, None


class _FusedHCGateMixFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_normed: torch.Tensor,
        gate_logits: torch.Tensor,
        hc_count: int,
        hidden_size: int,
    ) -> torch.Tensor:
        hip_mod = load_hip_kernels()
        ctx.save_for_backward(x_normed, gate_logits)
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        if hip_mod is not None and hasattr(hip_mod, "hc_gate_mix_fwd") and x_normed.is_cuda:
            return hip_mod.hc_gate_mix_fwd(
                x_normed.contiguous(), gate_logits.contiguous(), hc_count, hidden_size
            )
        w = torch.sigmoid(gate_logits).unflatten(-1, (hc_count, hidden_size))
        xv = x_normed.unflatten(-1, (hc_count, hidden_size))
        return (w * xv).mean(dim=-2)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_normed, gate_logits = ctx.saved_tensors
        hip_mod = load_hip_kernels()
        if hip_mod is not None and hasattr(hip_mod, "hc_gate_mix_bwd") and grad_out.is_cuda:
            gx, gg = hip_mod.hc_gate_mix_bwd(
                grad_out.contiguous(),
                x_normed.contiguous(),
                gate_logits.contiguous(),
                ctx.hc_count,
                ctx.hidden_size,
            )
            return gx, gg, None, None

        hc, h = ctx.hc_count, ctx.hidden_size
        inv_hc = 1.0 / hc
        sig = torch.sigmoid(gate_logits.float()).unflatten(-1, (hc, h))
        xv = x_normed.float().unflatten(-1, (hc, h))
        gf = grad_out.float().unsqueeze(-2)
        gx = (gf * sig * inv_hc).flatten(-2).to(x_normed.dtype)
        gg = (gf * xv * sig * (1.0 - sig) * inv_hc).flatten(-2).to(gate_logits.dtype)
        return gx, gg, None, None


def fused_hc_pre(
    hyper_input: torch.Tensor,
    hc_norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused Hyper-Connection grouped RMSNorm + low-rank gate mix + inject projection."""
    x_normed = _FusedHCGroupedRMSNormFn.apply(hyper_input, hc_norm_weight, hc_count, hidden_size, eps)
    lowrank = F.silu(F.linear(x_normed, w_down) / hc_count)
    gate_logits = F.linear(lowrank, w_up)
    mixed = _FusedHCGateMixFn.apply(x_normed, gate_logits, hc_count, hidden_size)
    if w_inject is None:
        return mixed, None
    injection_weights = 2.0 * torch.sigmoid(F.linear(x_normed, w_inject) / hc_count)
    return mixed, injection_weights


def fused_hc_combine(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
) -> torch.Tensor:
    """Fused Hyper-Connection multi-stream residual add."""
    return _FusedHCCombineFn.apply(hyper_input, block_output, injection_weights)
