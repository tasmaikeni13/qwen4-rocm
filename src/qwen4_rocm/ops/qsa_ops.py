"""Autograd wrappers for QSA indexer scoring and top-k compression ops."""

from __future__ import annotations

from typing import Any

import torch

from .hip_loader import load_hip_kernels


class _FusedQSAIndexerScoresFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k_blocks: torch.Tensor, scale: float) -> torch.Tensor:
        # q: [B, Tq, H_idx, D], k_blocks: [B, N_blk, D]
        hip_mod = load_hip_kernels()
        ctx.save_for_backward(q, k_blocks)
        ctx.scale = scale
        if hip_mod is not None and hasattr(hip_mod, "qsa_indexer_scores_fwd") and q.is_cuda:
            return hip_mod.qsa_indexer_scores_fwd(q.contiguous(), k_blocks.contiguous(), scale)
        raw = torch.matmul(q.float(), k_blocks.transpose(-1, -2).float().unsqueeze(1))
        return raw.relu().sum(dim=-2) * scale

    @staticmethod
    def backward(ctx: Any, grad_scores: torch.Tensor):
        q, k_blocks = ctx.saved_tensors
        scale = ctx.scale
        hip_mod = load_hip_kernels()
        if hip_mod is not None and hasattr(hip_mod, "qsa_indexer_scores_bwd") and grad_scores.is_cuda:
            gq, gk = hip_mod.qsa_indexer_scores_bwd(
                grad_scores.contiguous(), q.contiguous(), k_blocks.contiguous(), scale
            )
            return gq, gk, None

        # Reference backward through ReLU-sum reduction
        raw = torch.matmul(q.float(), k_blocks.transpose(-1, -2).float().unsqueeze(1))
        g_raw = (grad_scores.float().unsqueeze(-2) * scale) * (raw > 0)
        gq = torch.matmul(g_raw, k_blocks.float().unsqueeze(1)).to(q.dtype)
        # g_raw: [B, Tq, H_idx, N_blk], q: [B, Tq, H_idx, D] -> gk: [B, N_blk, D]
        gk = torch.einsum("bthn,bthd->bnd", g_raw, q.float()).to(k_blocks.dtype)
        return gq, gk, None


def fused_qsa_indexer_scores(q: torch.Tensor, k_blocks: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute ReLU-summed QSA indexer block scores without intermediate [B, T, H, N] allocation."""
    return _FusedQSAIndexerScoresFn.apply(q, k_blocks, scale)
