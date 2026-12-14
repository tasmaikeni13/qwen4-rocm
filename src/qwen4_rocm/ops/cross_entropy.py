"""Chunked and online-softmax linear cross-entropy for the 248,320-row Qwen4 vocabulary.

Materializing full ``[B * T, 248320]`` FP32 logits plus softmax backward buffers
consumes 20-30+ GiB at modest batch lengths (8K tokens) and OOMs above 32K.
Here we implement an exact autograd function that filters ``ignore_index``
positions upfront and evaluates logits + gradients in bounded token chunks
(``chunk_size`` rows at a time), keeping logit peak memory constant (<1 GiB for
``chunk_size=1024``) regardless of context length.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .hip_loader import load_hip_kernels


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_dim = orig_shape[-1]
        flat_x = hidden_states.reshape(-1, hidden_dim)
        flat_y = labels.reshape(-1)

        valid_mask = flat_y != ignore_index
        valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        num_valid = int(valid_indices.numel())

        if num_valid == 0:
            ctx.empty = True
            ctx.input_shape = orig_shape
            ctx.input_dtype = hidden_states.dtype
            ctx.input_device = hidden_states.device
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.weight_device = weight.device
            ctx.weight_requires_grad = weight.requires_grad
            return hidden_states.new_zeros((), dtype=torch.float32)

        x_valid = flat_x.index_select(0, valid_indices).contiguous()
        y_valid = flat_y.index_select(0, valid_indices).long().contiguous()

        hip_mod = load_hip_kernels()
        has_hip_fwd = hip_mod is not None and hasattr(hip_mod, "softmax_ce_fwd") and flat_x.is_cuda

        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
        with torch.no_grad():
            for start in range(0, num_valid, chunk_size):
                end = min(start + chunk_size, num_valid)
                logits_c = F.linear(x_valid[start:end].to(weight.dtype), weight)
                if has_hip_fwd:
                    loss_sum = loss_sum + hip_mod.softmax_ce_fwd(logits_c, y_valid[start:end]).sum()
                else:
                    loss_sum = loss_sum + F.cross_entropy(logits_c.float(), y_valid[start:end], reduction="sum")

        ctx.empty = False
        ctx.save_for_backward(x_valid, weight, y_valid, valid_indices)
        ctx.orig_shape = orig_shape
        ctx.num_valid = num_valid
        ctx.chunk_size = chunk_size
        ctx.input_requires_grad = hidden_states.requires_grad
        ctx.weight_requires_grad = weight.requires_grad
        return loss_sum / num_valid

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        if ctx.empty:
            gx = torch.zeros(ctx.input_shape, dtype=ctx.input_dtype, device=ctx.input_device)
            gw = (
                torch.zeros(ctx.weight_shape, dtype=ctx.weight_dtype, device=ctx.weight_device)
                if ctx.weight_requires_grad
                else None
            )
            return gx, gw, None, None, None

        x_valid, weight, y_valid, valid_indices = ctx.saved_tensors
        num_valid = ctx.num_valid
        chunk_size = ctx.chunk_size
        scale = (grad_output.float() / num_valid).to(torch.float32)

        grad_x_valid = torch.empty_like(x_valid) if ctx.input_requires_grad else None
        grad_w_acc = (
            torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
            if ctx.weight_requires_grad
            else None
        )

        hip_mod = load_hip_kernels()
        has_hip_grad = hip_mod is not None and hasattr(hip_mod, "softmax_ce_grad_inplace") and x_valid.is_cuda

        for start in range(0, num_valid, chunk_size):
            end = min(start + chunk_size, num_valid)
            x_c = x_valid[start:end].to(weight.dtype)
            y_c = y_valid[start:end]
            logits_c = F.linear(x_c, weight)

            if has_hip_grad:
                # In-place HIP kernel turns logits_c -> softmax(logits_c) - onehot(y_c) * scale
                # directly inside logits_c without extra full-vocab tensor allocations.
                grad_logits_c = hip_mod.softmax_ce_grad_inplace(logits_c, y_c, scale.item())
                grad_logits_cast = grad_logits_c.to(weight.dtype)
            else:
                probs_c = F.softmax(logits_c.float(), dim=-1)
                row_idx = torch.arange(end - start, device=probs_c.device)
                probs_c[row_idx, y_c] -= 1.0
                probs_c.mul_(scale)
                grad_logits_cast = probs_c.to(weight.dtype)

            if ctx.input_requires_grad:
                grad_x_valid[start:end] = (grad_logits_cast @ weight).to(x_valid.dtype)
            if ctx.weight_requires_grad:
                grad_w_acc.add_((grad_logits_cast.t() @ x_c).float())

        if ctx.input_requires_grad:
            hidden_dim = ctx.orig_shape[-1]
            total_rows = int(torch.tensor(ctx.orig_shape[:-1]).prod().item())
            grad_flat = torch.zeros((total_rows, hidden_dim), dtype=x_valid.dtype, device=x_valid.device)
            grad_flat.index_copy_(0, valid_indices, grad_x_valid)
            grad_x = grad_flat.view(ctx.orig_shape)
        else:
            grad_x = None

        grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
        return grad_x, grad_w, None, None, None


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute exact linear-projection cross-entropy loss without full-vocab logit materialization."""
    return _ChunkedLinearCrossEntropyFn.apply(
        hidden_states,
        lm_head_weight,
        labels,
        ignore_index,
        chunk_size,
    )
