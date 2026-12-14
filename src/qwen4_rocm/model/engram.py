"""Layer-2 Engram / Per-Layer N-gram Embedding (PLE) with CPU host offloading.

Qwen4-35B-A3B injects deterministic hashed bigram and trigram features at decoder
layer 2 (0-indexed layer 1). Because the raw table has 160,003,584 rows of width
128 (~41 GB in BF16), single-GPU execution on 1x MI300X can keep the table in
system RAM while transferring only the gathered ``[B*T, 16, 128]`` rows per step
over PCIe. Smaller proxy models set ``ple_offload_to_host=False`` to keep the
table GPU-resident and trainable via standard autograd.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Qwen4TextConfig
from .norms import Qwen4RMSNorm

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> torch.Tensor:
    """Derive deterministic odd 64-bit mixing multipliers matching Qwen4's hash."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class _HostOffloadGather(torch.autograd.Function):
    """Gather rows from a host-resident BF16 table with optional host gradient accumulation."""

    @staticmethod
    def forward(
        ctx: Any,
        table_cpu: torch.Tensor,
        indices_gpu: torch.Tensor,
        requires_grad: bool,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        target_device = indices_gpu.device
        flat_idx = indices_gpu.reshape(-1).to("cpu", non_blocking=False)
        # Perform fast vectorized CPU gather, then stage into pinned memory for async H2D DMA
        gathered_cpu = table_cpu.index_select(0, flat_idx).view(*indices_gpu.shape, table_cpu.shape[-1])
        if target_device.type == "cuda":
            try:
                gathered_cpu = gathered_cpu.pin_memory()
                out = gathered_cpu.to(device=target_device, dtype=target_dtype, non_blocking=True)
            except RuntimeError:
                out = gathered_cpu.to(device=target_device, dtype=target_dtype)
        else:
            out = gathered_cpu.to(dtype=target_dtype)
        ctx.save_for_backward(flat_idx if requires_grad else torch.empty(0, dtype=torch.long))
        ctx.table_cpu = table_cpu
        ctx.requires_table_grad = requires_grad
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        if not ctx.requires_table_grad:
            return None, None, None, None
        (flat_idx,) = ctx.saved_tensors
        grad_cpu = grad_output.reshape(-1, ctx.table_cpu.shape[-1]).to("cpu", dtype=ctx.table_cpu.dtype)
        if ctx.table_cpu.grad is None:
            ctx.table_cpu.grad = torch.zeros_like(ctx.table_cpu)
        ctx.table_cpu.grad.index_add_(0, flat_idx, grad_cpu)
        return None, None, None, None


class NGramEmbedding(nn.Module):
    """Hashed bigram and trigram embedding lookup over raw token IDs.

    Hashes raw ``input_ids`` (including image placeholder tokens) modulo distinct
    prime table sizes per head. N-gram context resets cleanly at ``eos_token_id``
    and at packed document boundaries (``seq_idx``) so adjacent packed documents
    never contaminate each other's n-gram hashes.
    """

    def __init__(
        self,
        config: Qwen4TextConfig,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        self.eos_token_id = config.canonical_eos_token_id
        self.offload_to_host = config.ple_offload_to_host

        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.head_vocab_sizes = head_vocab_sizes
        self.head_offsets = head_offsets
        self.total_vocab_size = total_vocab_size

        divisor = config.make_ngram_vocab_size_divisible_by
        self.padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor

        self.register_buffer(
            "layer_multipliers",
            build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed),
        )
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(head_vocab_sizes, dtype=torch.long), persistent=False)
        self.register_buffer("ngram_heads_offsets", torch.tensor(head_offsets, dtype=torch.long), persistent=False)

        if self.offload_to_host:
            # Keep the 20.5B table out of nn.Module GPU parameters so model.to('cuda')
            # does not copy 41 GB into HBM3. Still expose .ngram_embedding_host for loaders.
            self.ngram_embedding = None
            self.register_buffer(
                "ngram_embedding_host",
                torch.empty(self.padded_vocab_size, self.head_dim_per_ngram, dtype=torch.bfloat16, device="cpu"),
                persistent=False,
            )
            self.host_trainable = False
        else:
            self.ngram_embedding = nn.Embedding(self.padded_vocab_size, self.head_dim_per_ngram)
            self.register_buffer("ngram_embedding_host", None, persistent=False)
            self.host_trainable = False

    def set_offload_to_host(self, offload: bool) -> None:
        """Toggle between host CPU table and GPU-resident nn.Embedding."""
        if offload == self.offload_to_host:
            return
        if offload:
            weight = self.ngram_embedding.weight.detach().to("cpu", dtype=torch.bfloat16)
            self.ngram_embedding = None
            self.register_buffer("ngram_embedding_host", weight, persistent=False)
            self.offload_to_host = True
        else:
            weight = self.ngram_embedding_host
            self.ngram_embedding = nn.Embedding(self.padded_vocab_size, self.head_dim_per_ngram)
            self.ngram_embedding.weight.data.copy_(weight)
            self.register_buffer("ngram_embedding_host", None, persistent=False)
            self.offload_to_host = False

    def _shift_right_ignore_eos(
        self,
        token_ids: torch.Tensor,
        shift: int,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
        eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
        segment_start = previous_eos + 1

        if seq_idx is not None:
            # Packed THD sequences carry per-token document IDs; start a fresh n-gram
            # segment wherever seq_idx increments (accounting for any prepended context).
            is_start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (seq_len - seq_idx.shape[1] + 1, 0))
            packed_start = torch.cummax(torch.where(is_start, positions, 0), dim=1).values
            segment_start = torch.maximum(segment_start, packed_start)

        position_in_segment = positions.unsqueeze(0) - segment_start
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
        shifted = token_ids.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        prev_context: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute hashed indices ``[B, T, ngram_heads]`` and updated trailing context."""
        ids = input_ids.long()
        batch_size, seq_len = ids.shape
        if prev_context is not None:
            previous_context = prev_context.to(device=ids.device, dtype=torch.long)
        else:
            previous_context = ids.new_full((batch_size, self.context_len), self.eos_token_id)

        token_history = torch.cat([previous_context, ids], dim=-1)
        new_context = token_history[:, -self.context_len :]
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift, seq_idx=seq_idx)
            for shift in range(self.ngram_size)
        ]

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))

        ngram_ids = torch.cat(blocks, dim=-1)[:, -seq_len:]
        return ngram_ids, new_context

    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Any | None = None,
        seq_idx: torch.Tensor | None = None,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        prev_ctx = cache.get_ple_token_context(self.layer_idx) if cache is not None else None
        ngram_ids, new_ctx = self.compute_ngram_ids(input_ids, prev_context=prev_ctx, seq_idx=seq_idx)
        if cache is not None:
            cache.update_ple_token_context(self.layer_idx, new_ctx)

        if self.offload_to_host:
            emb = _HostOffloadGather.apply(
                self.ngram_embedding_host,
                ngram_ids,
                self.host_trainable and torch.is_grad_enabled(),
                target_dtype,
            )
            return emb.flatten(-2)

        emb_device = self.ngram_embedding.weight.device
        return self.ngram_embedding(ngram_ids.to(emb_device)).to(device=ngram_ids.device, dtype=target_dtype).flatten(-2)


def _dilated_causal_conv1d_packed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dilation: int,
    seq_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Apply causal depthwise conv1d while blocking taps across packed document boundaries.

    When ``seq_idx`` is ``None``, reduces to standard padded depthwise ``F.conv1d``.
    When ``seq_idx`` ``[B, T]`` is provided, each tap offset ``k * dilation`` is
    zeroed whenever ``seq_idx[b, t - k * dilation] != seq_idx[b, t]``.
    """
    # x: [B, C, T], weight: [C, K]
    batch_size, channels, seq_len = x.shape
    kernel_size = weight.shape[-1]
    if seq_idx is None:
        pad_left = (kernel_size - 1) * dilation
        x_pad = F.pad(x, (pad_left, 0))
        out = F.conv1d(x_pad, weight.unsqueeze(1), bias=bias, padding=0, groups=channels, dilation=dilation)
        return F.silu(out)

    # Explicit boundary-safe tap sum over small kernel_size (default K=4)
    out = torch.zeros_like(x, dtype=torch.float32)
    w_f = weight.float()
    x_f = x.float()
    for k in range(kernel_size):
        lag = (kernel_size - 1 - k) * dilation
        if lag == 0:
            shifted_x = x_f
            valid = torch.ones((batch_size, 1, seq_len), dtype=torch.bool, device=x.device)
        elif lag < seq_len:
            shifted_x = F.pad(x_f[:, :, :-lag], (lag, 0))
            same_doc = seq_idx[:, lag:] == seq_idx[:, :-lag]
            valid = F.pad(same_doc, (lag, 0), value=False).unsqueeze(1)
        else:
            continue
        contrib = shifted_x * w_f[:, k].view(1, channels, 1)
        out = out + torch.where(valid, contrib, 0.0)
    if bias is not None:
        out = out + bias.float().view(1, channels, 1)
    return F.silu(out).to(x.dtype)


class PLELayer(nn.Module):
    """Layer-2 Engram / Per-Layer Embedding injection module."""

    def __init__(self, config: Qwen4TextConfig, layer_idx: int, ple_layer_index: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim or config.hidden_size
        hc_hidden_size = self.hidden_size * self.hc_count

        self.ple_embedding = NGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
        conv_kernel_size = config.ple_conv_kernel_size
        conv_dilation = config.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation

        self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = Qwen4RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=conv_kernel_size,
            groups=hc_hidden_size,
            dilation=conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)

    def _short_conv(
        self,
        hidden_states: torch.Tensor,
        cache: Any | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        x = hidden_states.transpose(1, 2)  # [B, HC*H, T]
        weight = self.conv1d.weight.squeeze(1)
        dilation = self.conv1d.dilation[0]

        if cache is not None:
            x_hist = cache.update_ple_conv_state(self.layer_idx, x, self.short_conv_state_len)
            # With cached prefix prepended, padding=0 yields exact causal conv across boundary
            conv_out = F.conv1d(x_hist.to(weight.dtype), weight.unsqueeze(1), bias=self.conv1d.bias, padding=0, groups=x.shape[1], dilation=dilation)
            conv_out = F.silu(conv_out[:, :, -seq_len:]).to(hidden_states.dtype)
            return conv_out.transpose(1, 2)

        out = _dilated_causal_conv1d_packed(x.to(weight.dtype), weight, self.conv1d.bias, dilation, seq_idx)
        return out.to(hidden_states.dtype).transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache: Any | None = None,
        conv_mask: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embeddings = self.ple_embedding(
            input_ids,
            cache=cache,
            seq_idx=seq_idx,
            target_dtype=self.key_proj.weight.dtype,
        )
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))

        # Signed-sqrt compression before sigmoid gate prevents extreme key/query dot-products from saturating
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)

        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        if conv_mask is not None:
            mask = conv_mask.unsqueeze(-1).to(gated_value.dtype)
            gated_value = gated_value * mask
            gated_value_normed = gated_value_normed * mask

        return gated_value + self._short_conv(gated_value_normed, cache=cache, seq_idx=seq_idx)
