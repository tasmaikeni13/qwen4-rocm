"""Multi-Token Prediction (MTP) head for Qwen4 training and speculative decoding.

In Qwen4-35B-A3B, the 1-layer MTP module mirrors a QSA+MoE+HC decoder layer:
- ``pre_fc_norm_embedding`` normalizes the next-token embedding ``[B, T, H]``,
  projected by ``fc_embedding``.
- ``pre_fc_norm_hidden`` normalizes the 4-stream pre-mixer backbone state
  ``[B, T, hc_count * H]`` (per-branch RMSNorm with ``group_size=H``),
  projected per branch by the shared ``fc_hidden``.
- The embedding residual is added across all 4 branches, passed through the QSA +
  MoE + HC decoder block, and collapsed via ``mtp.hyper_connection_mixer`` to
  produce logits while retaining the pre-mixer 4-stream state for multi-step
  speculative drafting.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..config import Qwen4TextConfig
from .hyper_connection import GatedResidual
from .moe import Qwen4SparseMoeBlock
from .norms import Qwen4RMSNorm
from .qsa import QwenSparseAttention, create_compression_mask


class Qwen4MTPBlock(nn.Module):
    """Single QSA + MoE + HC decoder layer inside the MTP predictor."""

    def __init__(self, config: Qwen4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = QwenSparseAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen4SparseMoeBlock(config)
        self.attn_hyper_connection = GatedResidual(config, use_combine=True)
        self.mlp_hyper_connection = GatedResidual(config, use_combine=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compression_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_in, hyper_in, inj = self.attn_hyper_connection(hidden_states)
        attn_out = self.self_attn(
            attn_in,
            position_embeddings=position_embeddings,
            compression_mask=compression_mask,
            cache=cache,
            cu_seqlens=cu_seqlens,
        )
        hidden_states = self.attn_hyper_connection.combine(hyper_in, attn_out, inj)

        mlp_in, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        mlp_out, router_logits = self.mlp(mlp_in)
        hidden_states = self.mlp_hyper_connection.combine(hyper_in, mlp_out, inj)
        return hidden_states, router_logits


class Qwen4MTPHead(nn.Module):
    """Checkpoint-compatible Qwen4 Multi-Token Prediction module."""

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.num_mtp_layers = config.num_mtp_layers

        self.pre_fc_norm_embedding = Qwen4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            config.hc_count * config.hidden_size,
            group_size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.fc_embedding = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # In checkpoint weights, mtp.layers.0 sits right after the main backbone layers in cache indexing
        self.layers = nn.ModuleList(
            [Qwen4MTPBlock(config, layer_idx=config.num_hidden_layers + i) for i in range(self.num_mtp_layers)]
        )
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False)

    def forward_step(
        self,
        next_token_embeds: torch.Tensor,
        prev_multi_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compression_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        cu_seqlens: torch.Tensor | None = None,
        step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one MTP prediction step.

        Returns:
            collapsed_hidden: ``[B, T, H]`` ready for the shared ``lm_head``.
            next_multi_hidden: ``[B, T, hc_count * H]`` passed into subsequent speculative steps.
            router_logits: ``[B*T, num_experts]`` from the MTP MoE block.
        """
        e_proj = self.fc_embedding(self.pre_fc_norm_embedding(next_token_embeds))
        h_normed = self.pre_fc_norm_hidden(prev_multi_hidden).unflatten(-1, (self.hc_count, self.hidden_size))
        h_proj = self.fc_hidden(h_normed)
        fused = (h_proj + e_proj.unsqueeze(-2)).flatten(-2)

        block = self.layers[step_idx % len(self.layers)]
        if compression_mask is None:
            compression_mask = create_compression_mask(
                fused.shape[0],
                fused.shape[1],
                attention_mask=None,
                device=fused.device,
                cache=cache,
                layer_idx=block.layer_idx,
                group_size=self.config.indexer_compress_ratio,
                cu_seqlens=cu_seqlens,
            )

        multi_hidden, router_logits = block(
            fused,
            position_embeddings=position_embeddings,
            compression_mask=compression_mask,
            cache=cache,
            cu_seqlens=cu_seqlens,
        )
        collapsed_hidden = self.hyper_connection_mixer(multi_hidden)
        return collapsed_hidden, multi_hidden, router_logits
