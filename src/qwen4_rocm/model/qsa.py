"""Qwen Sparse Attention (QSA) with 4-token compressed block MQA indexer.

Every 4th decoder layer (layers 3, 7, ..., 39) and the 1-layer MTP head use QSA:
1. Project hidden states to 4 indexer query heads and 1 shared indexer key head
   (128 dims each), applying Q/K RMSNorm and M-RoPE.
2. Group consecutive valid keys into non-overlapping blocks of 4 tokens, compute
   per-block mean, apply ``k_layernorm``, and rotate by the first token's M-RoPE.
3. Score every complete block as ``sum_h ReLU(q_h . k_block) / sqrt(d_idx)`` and
   select the top ``budget // 4`` (= 512) causal blocks plus the unfinished tail.
4. Run grouped-query main attention (16 Q heads, 2 KV heads, head_dim=256) masked
   exclusively to the selected sparse tokens, followed by sigmoid output gating.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Qwen4TextConfig
from .norms import Qwen4RMSNorm
from .rope import apply_rotary_pos_emb


def create_varlen_compression_mask(
    seq_len: int,
    cu_seqlens: torch.Tensor,
    group_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Create cumulative valid-token counts aligned to QSA group boundaries for THD packs.

    Each packed document starts at a fresh multiple of ``group_size`` with at
    least one unused separator slot so sequence jumps (``diff > 1``) cleanly
    isolate block compression and top-k selection per document.
    """
    cu = cu_seqlens.to(device=device, dtype=torch.long)
    lengths = cu.diff()
    offsets = F.pad((lengths // group_size + 1).cumsum(0), (1, 0)) * group_size - cu
    positions = torch.arange(seq_len, device=device)
    seq_ids = torch.searchsorted(cu[1:], positions, right=True)
    counts = positions + offsets[seq_ids] + 1
    capacity = max(0, (cu.numel() - 2) * group_size)
    return torch.cat((torch.arange(-capacity, 1, device=device), counts))


def create_compression_mask(
    batch_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
    device: torch.device,
    cache: Any | None = None,
    layer_idx: int | None = None,
    group_size: int = 4,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build cumulative valid-token count tensor consumed by ``QSAIndexer``."""
    if cu_seqlens is not None:
        return create_varlen_compression_mask(seq_len, cu_seqlens, group_size, device)

    q_offset = 0
    kv_length = seq_len
    if cache is not None and layer_idx is not None:
        q_offset = cache.get_qsa_query_offset(layer_idx)
        kv_length = cache.get_qsa_kv_length(layer_idx, seq_len)

    positions = torch.arange(-kv_length, 1, device=device) + q_offset + seq_len
    if attention_mask is None:
        return positions.expand(batch_size, -1).contiguous()

    # Handle case where attention_mask spans past+current tokens or only current tokens
    if attention_mask.shape[1] < q_offset + seq_len:
        pad_ones = attention_mask.new_ones((batch_size, q_offset + seq_len - attention_mask.shape[1]))
        full_mask = torch.cat([pad_ones, attention_mask], dim=1)
    else:
        full_mask = attention_mask
    prefix = F.pad(full_mask.to(device=device).cumsum(-1, dtype=torch.long), (1, 0))
    return torch.where(positions < 0, positions, prefix.index_select(1, positions.clamp_min(0)))


def prepare_compression_groups(
    states: torch.Tensor,
    compression_mask: torch.Tensor,
    group_size: int,
    tail: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack valid incoming states (and optional cached tail) into 4-token blocks."""
    batch_size, seq_length, dim = states.shape
    device = states.device
    candidate_length = compression_mask.shape[-1] - 1 if compression_mask.ndim == 1 else seq_length
    num_candidates = (candidate_length + group_size - 1) // group_size

    counts = torch.atleast_2d(compression_mask[..., -(seq_length + 1) :])
    past_groups = counts[:, :1] // group_size
    new_groups = counts[:, -1:] // group_size - past_groups

    if tail is None:
        window = states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
    else:
        window = F.pad(tail, (0, 0, 0, num_candidates * group_size))

    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0)
    valid = counts.diff(dim=1) > 0
    window.scatter_add_(
        1,
        slots[..., None].expand_as(states),
        states.masked_fill(~valid[..., None], 0),
    )
    groups = window.unflatten(1, (-1, group_size))
    batch_indices = torch.arange(batch_size, device=device)
    new_tail = groups[batch_indices, new_groups.squeeze(1)]
    return groups[:, :-1], new_tail


def select_compression_indices(
    scores: torch.Tensor,
    compression_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
) -> torch.Tensor:
    """Select top-(budget // group_size) complete causal blocks + unfinished tail."""
    mask_2d = torch.atleast_2d(compression_mask)
    counts = mask_2d[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size

    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    masked_scores = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    k = min(group_budget, masked_scores.shape[-1])
    top_scores, groups = masked_scores.topk(k, dim=-1)
    groups = groups.masked_fill(top_scores == float("-inf"), -1)

    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)

    return (
        torch.searchsorted(mask_2d, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
        - 1
        + mask_2d[0, 0]
    )


def build_selection_mask(topk_indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    """Convert selected physical KV indices ``[B, Q, S]`` (-1 for invalid) into bool mask."""
    valid = (topk_indices >= 0) & (topk_indices < kv_length)
    safe = torch.where(valid, topk_indices, kv_length)
    mask = torch.zeros(*topk_indices.shape[:-1], kv_length + 1, dtype=torch.bool, device=topk_indices.device)
    mask.scatter_(-1, safe.long(), True)
    return mask[..., :kv_length].contiguous()


class QSAIndexer(nn.Module):
    """4-token compressed block Multi-Query Attention indexer for QSA."""

    def __init__(self, config: Qwen4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.use_fused_hip = False

        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compression_mask: torch.Tensor,
        cache: Any | None = None,
    ) -> torch.Tensor:
        batch_size, seq_length, _ = hidden_states.shape
        group_size = self.compress_ratio
        cos, sin = position_embeddings
        rope_dim = cos.shape[-1]

        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )
        q = self.q_layernorm(q.reshape(batch_size, seq_length, self.index_n_heads, self.index_head_dim))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(batch_size, seq_length, self.index_head_dim)

        tail = cache.get_qsa_compression_tail(self.layer_idx) if cache is not None else None
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, new_tail = prepare_compression_groups(states, compression_mask, group_size=group_size, tail=tail)

        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
        k_compressed = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k_compressed = apply_rotary_pos_emb(
            k_compressed.unsqueeze(2),
            cos=cos_groups[:, :, 0],
            sin=sin_groups[:, :, 0],
            unsqueeze_dim=2,
        ).squeeze(2)

        if cache is not None:
            k_compressed = cache.update_qsa_compressed_states(
                k_compressed,
                self.layer_idx,
                compression_mask,
                seq_length,
                group_size=group_size,
                tail=new_tail,
                raw_states=states,
            )

        if self.use_fused_hip and q.is_cuda:
            from ..ops.qsa_ops import fused_qsa_indexer_scores

            scores = fused_qsa_indexer_scores(q, k_compressed, 1.0 / math.sqrt(self.index_head_dim))
        else:
            # q: [B, Tq, H_idx, D] vs k_compressed: [B, N_blk, D] -> [B, Tq, H_idx, N_blk]
            raw = torch.matmul(q.float(), k_compressed.transpose(-1, -2).float().unsqueeze(1))
            scores = raw.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)

        return select_compression_indices(
            scores,
            compression_mask,
            budget=self.token_budget,
            group_size=group_size,
            include_tail=True,
        )


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


class QwenSparseAttention(nn.Module):
    """Qwen Sparse Attention (GQA + QSA block indexer + output sigmoid gate)."""

    def __init__(self, config: Qwen4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = QSAIndexer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compression_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        if compression_mask is None:
            compression_mask = create_compression_mask(
                batch_size,
                seq_len,
                attention_mask=None,
                device=hidden_states.device,
                cache=cache,
                layer_idx=self.layer_idx,
                group_size=self.indexer.compress_ratio,
                cu_seqlens=cu_seqlens,
            )

        q_and_gate = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim * 2)
        query_states, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(batch_size, seq_len, self.num_heads * self.head_dim)

        query_states = self.q_norm(query_states).transpose(1, 2)  # [B, H, T, D]
        key_states = self.k_norm(
            self.k_proj(hidden_states).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
        ).transpose(1, 2)
        value_states = (
            self.v_proj(hidden_states)
            .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update_qsa_kv(key_states, value_states, self.layer_idx)

        topk_indices = self.indexer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            compression_mask=compression_mask,
            cache=cache,
        )

        kv_len = key_states.shape[-2]
        bool_mask = build_selection_mask(topk_indices, kv_len).unsqueeze(1)  # [B, 1, Tq, kv_len]

        # During single-token decode over sparse KV indices, compact gather avoids scanning full kv_len
        if seq_len == 1 and kv_len > topk_indices.shape[-1] and not self.training:
            valid = topk_indices >= 0
            safe_idx = topk_indices.clamp_min(0)  # [B, 1, S]
            idx_expand = safe_idx.unsqueeze(1).expand(batch_size, self.num_key_value_heads, 1, -1)
            sel_k = torch.gather(key_states, 2, idx_expand.transpose(-1, -2).expand(-1, -1, -1, self.head_dim))
            sel_v = torch.gather(value_states, 2, idx_expand.transpose(-1, -2).expand(-1, -1, -1, self.head_dim))
            k_full = repeat_kv(sel_k, self.num_key_value_groups)
            v_full = repeat_kv(sel_v, self.num_key_value_groups)
            attn_mask = valid.unsqueeze(1)
            attn_out = F.scaled_dot_product_attention(
                query_states, k_full, v_full, attn_mask=attn_mask, scale=self.scaling
            )
        else:
            k_full = repeat_kv(key_states, self.num_key_value_groups)
            v_full = repeat_kv(value_states, self.num_key_value_groups)
            attn_out = F.scaled_dot_product_attention(
                query_states,
                k_full,
                v_full,
                attn_mask=bool_mask,
                dropout_p=0.0,
                scale=self.scaling,
            )

        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, self.num_heads * self.head_dim).contiguous()
        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)
