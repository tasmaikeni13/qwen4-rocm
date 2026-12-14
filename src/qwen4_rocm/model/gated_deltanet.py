"""Gated DeltaNet (GDN) linear attention layer for Qwen4.

30 out of the 40 decoder layers in Qwen4-35B-A3B use Gated DeltaNet instead of
softmax attention. Each layer maintains:
- A depthwise causal short convolution (kernel=4) over concatenated [Q, K, V]
- L2-normalized Q and K (with grouped value heads: 16 QK heads -> 32 V heads)
- Log-space decay g = -exp(A_log) * softplus(a + dt_bias) and update rate beta = sigmoid(b)
- A recurrent matrix state S of shape [B, num_v_heads, head_k_dim, head_v_dim]
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Qwen4TextConfig
from .norms import Qwen4RMSNormGated

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule as _fla_recurrent_gated_delta_rule,
    )

    HAS_FLA = True
except Exception:
    _fla_chunk_gated_delta_rule = None
    _fla_recurrent_gated_delta_rule = None
    HAS_FLA = False


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def causal_conv1d_packed(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply causal depthwise conv1d while strictly honoring packed document boundaries.

    Args:
        x: ``[B, C, T]`` tensor.
        weight: ``[C, K]`` depthwise convolution weights.
        seq_idx: optional ``[B, T]`` integer document IDs. Taps reaching into an
            earlier document are zeroed so adjacent packed documents cannot leak
            across convolution windows.
    """
    batch_size, channels, seq_len = x.shape
    kernel_size = weight.shape[-1]
    if seq_idx is None:
        out = F.conv1d(
            x.to(weight.dtype),
            weight.unsqueeze(1),
            bias=bias,
            padding=kernel_size - 1,
            groups=channels,
        )[:, :, :seq_len]
    else:
        # Compute explicit tap sum over small kernel_size (K=4) so cross-document taps are zeroed
        out = torch.zeros_like(x, dtype=torch.float32)
        x_f = x.float()
        w_f = weight.float()
        for k in range(kernel_size):
            lag = kernel_size - 1 - k
            if lag == 0:
                shifted_x = x_f
                valid = torch.ones((batch_size, 1, seq_len), dtype=torch.bool, device=x.device)
            elif lag < seq_len:
                shifted_x = F.pad(x_f[:, :, :-lag], (lag, 0))
                same_doc = seq_idx[:, lag:] == seq_idx[:, :-lag]
                valid = F.pad(same_doc, (lag, 0), value=False).unsqueeze(1)
            else:
                continue
            out = out + torch.where(valid, shifted_x * w_f[:, k].view(1, channels, 1), 0.0)
        if bias is not None:
            out = out + bias.float().view(1, channels, 1)
        out = out.to(x.dtype)

    if activation == "silu":
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported conv1d activation: {activation!r}")
    return out.to(x.dtype)


def _chunk_gdn_single_seq(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-PyTorch UT-transform chunkwise Gated DeltaNet matching HF reference."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]

    if num_k_heads != num_v_heads:
        repeat = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeat, dim=2)
        key = key.repeat_interleave(repeat, dim=2)

    q, k, v, b, decay = [
        t.transpose(1, 2).to(torch.float32).contiguous()
        for t in (query, key, value, beta, g)
    ]
    if use_qk_l2norm:
        q = l2norm(q, dim=-1, eps=1e-6)
        k = l2norm(k, dim=-1, eps=1e-6)
    q = q * (k_head_dim ** -0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))
        b = F.pad(b, (0, pad_size))
        decay = F.pad(decay, (0, pad_size))

    num_chunks = (sequence_length + pad_size) // chunk_size
    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q, k, k_beta, v_beta = [
        t.reshape(batch_size, num_v_heads, num_chunks, chunk_size, t.shape[-1])
        for t in (q, k, k_beta, v_beta)
    ]
    decay = decay.reshape(batch_size, num_v_heads, num_chunks, chunk_size)

    upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum_decay = decay.cumsum(dim=-1)
    pairwise_decay = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise_decay
    intra_attn = (q @ k.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    state = (
        torch.zeros(batch_size, num_v_heads, k_head_dim, v_head_dim, dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.to(dtype=torch.float32, device=q.device)
    )

    q_decayed = q * cum_decay.exp().unsqueeze(-1)
    k_decayed = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    out_chunks = []
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter = q_decayed[:, :, i] @ state
        out_chunks.append(inter + intra_attn[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k_decayed[:, :, i].transpose(-1, -2) @ v_new

    core_out = torch.stack(out_chunks, dim=2).reshape(batch_size, num_v_heads, -1, v_head_dim)
    core_out = core_out[:, :, :sequence_length].transpose(1, 2).contiguous().to(initial_dtype)
    return core_out, (state if output_final_state else None)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunkwise Gated DeltaNet supporting packed THD batches via ``cu_seqlens``."""
    if cu_seqlens is None:
        return _chunk_gdn_single_seq(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm=use_qk_l2norm_in_kernel,
        )

    if query.shape[0] != 1:
        raise ValueError("Packed THD cu_seqlens requires batch_size == 1.")
    bounds = cu_seqlens.tolist()
    outputs = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end == start:
            continue
        doc_out, _ = _chunk_gdn_single_seq(
            query[:, start:end],
            key[:, start:end],
            value[:, start:end],
            g[:, start:end],
            beta[:, start:end],
            chunk_size=chunk_size,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm=use_qk_l2norm_in_kernel,
        )
        outputs.append(doc_out)
    return torch.cat(outputs, dim=1), None


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Token-by-token recurrent Gated DeltaNet for decode and short sequences."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    if num_k_heads != num_v_heads:
        repeat = num_v_heads // num_k_heads
        query = query.repeat_interleave(repeat, dim=2)
        key = key.repeat_interleave(repeat, dim=2)

    q, k, v, b, decay = [
        t.transpose(1, 2).to(torch.float32).contiguous()
        for t in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        q = l2norm(q, dim=-1, eps=1e-6)
        k = l2norm(k, dim=-1, eps=1e-6)
    q = q * (k_head_dim ** -0.5)

    state = (
        torch.zeros(batch_size, num_v_heads, k_head_dim, v_head_dim, dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.to(dtype=torch.float32, device=q.device)
    )
    outputs = []
    for i in range(sequence_length):
        q_t, k_t, v_t = q[:, :, i], k[:, :, i], v[:, :, i]
        state = state * decay[:, :, i].exp()[..., None, None]
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * b[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))

    core_out = torch.stack(outputs, dim=2).transpose(1, 2).contiguous().to(initial_dtype)
    return core_out, (state if output_final_state else None)


class GatedDeltaNet(nn.Module):
    """Qwen4 Gated DeltaNet linear-attention module."""

    def __init__(self, config: Qwen4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.use_fla = False  # Opt-in Triton FLA backend once parity is verified

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_v_heads).uniform_(0.01, 16)))

        self.norm = Qwen4RMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation=config.output_gate_type or config.hidden_act,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any | None = None,
        attention_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)

        batch_size, seq_len, _ = hidden_states.shape
        recurrent_state = cache.get_gdn_recurrent_state(self.layer_idx) if cache is not None else None

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        a = self.in_proj_a(hidden_states)

        conv_w = self.conv1d.weight.squeeze(1)
        if cache is not None:
            conv_state = cache.get_gdn_conv_state(self.layer_idx)
            if conv_state is not None and seq_len == 1 and not cache.is_recording_past(self.layer_idx):
                # Fast single-token decode conv update using ring buffer
                hist = torch.cat([conv_state, mixed_qkv], dim=-1).to(conv_w.dtype)
                cache.set_gdn_conv_state(self.layer_idx, hist[:, :, -(self.conv_kernel_size - 1) :])
                mixed_qkv = F.conv1d(hist, conv_w.unsqueeze(1), bias=self.conv1d.bias, padding=0, groups=self.conv_dim)
                mixed_qkv = F.silu(mixed_qkv[:, :, -1:]).to(hidden_states.dtype)
            else:
                hist = cache.update_gdn_conv_state(self.layer_idx, mixed_qkv, self.conv_kernel_size)
                mixed_qkv = F.conv1d(
                    hist.to(conv_w.dtype),
                    conv_w.unsqueeze(1),
                    bias=self.conv1d.bias,
                    padding=self.conv_kernel_size - 1,
                    groups=self.conv_dim,
                )[:, :, : hist.shape[-1]]
                mixed_qkv = F.silu(mixed_qkv[:, :, -seq_len:]).to(hidden_states.dtype)
        else:
            mixed_qkv = causal_conv1d_packed(
                mixed_qkv,
                conv_w,
                bias=self.conv1d.bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        # Evaluate decay gate in fp32 so A_log.exp() never overflows or hits -inf in low precision
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        if recurrent_state is not None and seq_len == 1 and not cache.is_recording_past(self.layer_idx):
            if self.use_fla and HAS_FLA and query.is_cuda:
                core_out, new_state = _fla_recurrent_gated_delta_rule(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                core_out, new_state = torch_recurrent_gated_delta_rule(
                    query,
                    key,
                    value,
                    g=g,
                    beta=beta,
                    initial_state=recurrent_state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
            cache.set_gdn_recurrent_state(self.layer_idx, new_state)
        else:
            num_keep = cache.get_recurrent_states_to_keep(self.layer_idx) if cache is not None else 0
            num_keep = min(num_keep, seq_len)
            eff_len = seq_len - num_keep

            if eff_len > 0:
                if self.use_fla and HAS_FLA and query.is_cuda:
                    chunk_out, chunk_state = _fla_chunk_gated_delta_rule(
                        query[:, :eff_len],
                        key[:, :eff_len],
                        value[:, :eff_len],
                        g=g[:, :eff_len],
                        beta=beta[:, :eff_len],
                        initial_state=recurrent_state,
                        output_final_state=cache is not None,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=cu_seqlens.to(torch.int32) if cu_seqlens is not None else None,
                    )
                else:
                    chunk_out, chunk_state = torch_chunk_gated_delta_rule(
                        query[:, :eff_len],
                        key[:, :eff_len],
                        value[:, :eff_len],
                        g=g[:, :eff_len],
                        beta=beta[:, :eff_len],
                        initial_state=recurrent_state,
                        output_final_state=cache is not None,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=cu_seqlens,
                    )
            else:
                chunk_out = query.new_empty((batch_size, 0, self.num_v_heads, self.head_v_dim))
                chunk_state = recurrent_state

            if num_keep == 0:
                core_out = chunk_out
                if cache is not None:
                    cache.set_gdn_recurrent_state(self.layer_idx, chunk_state)
            else:
                # Roll back checkpoints for speculative verification when recording past states
                outs = [chunk_out] if eff_len > 0 else []
                states = [chunk_state] if eff_len > 0 else []
                cur_state = chunk_state
                for i in range(eff_len, seq_len):
                    step_out, cur_state = torch_recurrent_gated_delta_rule(
                        query[:, i : i + 1],
                        key[:, i : i + 1],
                        value[:, i : i + 1],
                        g=g[:, i : i + 1],
                        beta=beta[:, i : i + 1],
                        initial_state=cur_state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                    )
                    outs.append(step_out)
                    states.append(cur_state)
                core_out = torch.cat(outs, dim=1)
                cache.set_gdn_recurrent_states_history(self.layer_idx, states)

        normed = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(normed.reshape(batch_size, seq_len, self.value_dim))
