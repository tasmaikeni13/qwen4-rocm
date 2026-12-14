"""Hybrid recurrent + sparse KV cache for stateful Qwen4 generation and MTP drafting.

Manages all four heterogeneous state kinds across a Qwen4 forward pass:
1. Gated DeltaNet layers (30 layers): fixed-shape conv ring buffers ``[B, conv_dim, K-1]``
   plus fp32 recurrent matrix states ``[B, num_v_heads, head_k_dim, head_v_dim]``.
2. Layer-2 Engram/PLE: 2-token raw-ID context ``[B, 2]`` + dilated conv buffer ``[B, HC*H, 9]``.
3. QSA sparse-attention layers (10 layers + optional MTP layer): KV cache stored in either
   BF16 or quantized NVFP4 (``uint8`` E2M1 + block-16 E4M3 scales) plus compressed block keys
   and partial 4-token compression tails.
4. Speculative decoding rollback: records per-step GDN/PLE snapshots during multi-token
   target verification and crops QSA KV/compressed buffers to the accepted prefix length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from ..config import Qwen4TextConfig
from ..ops.quant_ops import nvfp4_pack_kv, nvfp4_unpack_kv


@dataclass
class GDNLayerState:
    conv_state: torch.Tensor | None = None
    recurrent_state: torch.Tensor | None = None
    # Speculative rollback snapshots (recorded during multi-token verification)
    conv_history: list[torch.Tensor] = field(default_factory=list)
    recurrent_history: list[torch.Tensor] = field(default_factory=list)


@dataclass
class PLELayerState:
    token_context: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    token_history: list[torch.Tensor] = field(default_factory=list)
    conv_history: list[torch.Tensor] = field(default_factory=list)


@dataclass
class QSALayerState:
    key_cache: torch.Tensor | None = None
    value_cache: torch.Tensor | None = None
    # When nvfp4=True, key_cache/value_cache hold packed uint8 [B, H_kv, T, D//2 + D//16]
    compressed_keys: torch.Tensor | None = None
    compression_tail: torch.Tensor | None = None
    raw_indexer_states: torch.Tensor | None = None
    seq_len: int = 0


class HybridCache:
    """Stateful cache unifying GDN, Layer-2 Engram/PLE, QSA (BF16 or NVFP4), and MTP."""

    def __init__(
        self,
        config: Qwen4TextConfig,
        *,
        kv_dtype: str = "bf16",
        include_mtp: bool = True,
    ) -> None:
        if kv_dtype not in ("bf16", "nvfp4"):
            raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}; expected 'bf16' or 'nvfp4'.")
        self.config = config
        self.kv_dtype = kv_dtype
        self.num_layers = config.num_hidden_layers + (config.num_mtp_layers if include_mtp else 0)
        self.gdn_states: dict[int, GDNLayerState] = {}
        self.ple_states: dict[int, PLELayerState] = {}
        self.qsa_states: dict[int, QSALayerState] = {}
        self._recording_past: bool = False
        self._recurrent_keep_steps: int = 0

    def activate_past_recording(self, num_steps: int) -> None:
        self._recording_past = True
        self._recurrent_keep_steps = num_steps
        for st in self.gdn_states.values():
            st.conv_history.clear()
            st.recurrent_history.clear()
        for st in self.ple_states.values():
            st.token_history.clear()
            st.conv_history.clear()

    def deactivate_past_recording(self) -> None:
        self._recording_past = False
        self._recurrent_keep_steps = 0

    def is_recording_past(self, layer_idx: int) -> bool:
        return self._recording_past

    def get_recurrent_states_to_keep(self, layer_idx: int) -> int:
        return self._recurrent_keep_steps if self._recording_past else 0

    def get_seq_length(self, layer_idx: int | None = None) -> int:
        if layer_idx is not None and layer_idx in self.qsa_states:
            return self.qsa_states[layer_idx].seq_len
        for st in self.qsa_states.values():
            return st.seq_len
        return 0

    def memory_bytes(self) -> dict[str, int]:
        """Report exact allocated cache bytes broken down by subsystem."""
        qsa_bytes = 0
        for st in self.qsa_states.values():
            for t in (st.key_cache, st.value_cache, st.compressed_keys, st.compression_tail):
                if t is not None:
                    qsa_bytes += t.numel() * t.element_size()
        gdn_bytes = 0
        for st in self.gdn_states.values():
            for t in (st.conv_state, st.recurrent_state):
                if t is not None:
                    gdn_bytes += t.numel() * t.element_size()
        ple_bytes = 0
        for st in self.ple_states.values():
            for t in (st.token_context, st.conv_state):
                if t is not None:
                    ple_bytes += t.numel() * t.element_size()
        return {
            "qsa_bytes": qsa_bytes,
            "gdn_bytes": gdn_bytes,
            "ple_bytes": ple_bytes,
            "total_bytes": qsa_bytes + gdn_bytes + ple_bytes,
        }

    # --- GDN state API ---
    def get_gdn_conv_state(self, layer_idx: int) -> torch.Tensor | None:
        st = self.gdn_states.get(layer_idx)
        return st.conv_state if st is not None else None

    def set_gdn_conv_state(self, layer_idx: int, state: torch.Tensor) -> None:
        st = self.gdn_states.setdefault(layer_idx, GDNLayerState())
        st.conv_state = state

    def update_gdn_conv_state(self, layer_idx: int, x: torch.Tensor, kernel_size: int) -> torch.Tensor:
        st = self.gdn_states.setdefault(layer_idx, GDNLayerState())
        state_len = kernel_size - 1
        if st.conv_state is None:
            zeros = x.new_zeros(x.shape[0], x.shape[1], state_len)
            hist = torch.cat([zeros, x], dim=-1)
        else:
            hist = torch.cat([st.conv_state, x], dim=-1)

        if self._recording_past and self._recurrent_keep_steps > 0:
            # Index i in [0 .. keep_steps-1] corresponds to the conv state AFTER token i of the verified slice
            seq_len = x.shape[-1]
            eff = max(0, seq_len - self._recurrent_keep_steps)
            st.conv_history = [hist[:, :, eff + i + 1 : eff + i + 1 + state_len].clone() for i in range(seq_len - eff)]
        st.conv_state = hist[:, :, -state_len:].contiguous()
        return hist

    def get_gdn_recurrent_state(self, layer_idx: int) -> torch.Tensor | None:
        st = self.gdn_states.get(layer_idx)
        return st.recurrent_state if st is not None else None

    def set_gdn_recurrent_state(self, layer_idx: int, state: torch.Tensor) -> None:
        st = self.gdn_states.setdefault(layer_idx, GDNLayerState())
        st.recurrent_state = state

    def set_gdn_recurrent_states_history(self, layer_idx: int, states: list[torch.Tensor]) -> None:
        st = self.gdn_states.setdefault(layer_idx, GDNLayerState())
        st.recurrent_history = states
        if states:
            st.recurrent_state = states[-1]

    # --- Layer-2 PLE state API ---
    def get_ple_token_context(self, layer_idx: int) -> torch.Tensor | None:
        st = self.ple_states.get(layer_idx)
        return st.token_context if st is not None else None

    def update_ple_token_context(self, layer_idx: int, new_ctx: torch.Tensor) -> None:
        st = self.ple_states.setdefault(layer_idx, PLELayerState())
        if self._recording_past and self._recurrent_keep_steps > 0:
            # Store trailing context snapshots alongside conv history
            if st.token_context is None:
                prev = new_ctx.new_full((new_ctx.shape[0], new_ctx.shape[1]), self.config.canonical_eos_token_id)
            else:
                prev = st.token_context
            st.token_history.append(new_ctx.clone())
            _ = prev
        st.token_context = new_ctx

    def update_ple_conv_state(self, layer_idx: int, x: torch.Tensor, state_len: int) -> torch.Tensor:
        st = self.ple_states.setdefault(layer_idx, PLELayerState())
        if st.conv_state is None:
            zeros = x.new_zeros(x.shape[0], x.shape[1], state_len)
            hist = torch.cat([zeros, x], dim=-1)
        else:
            hist = torch.cat([st.conv_state, x], dim=-1)
        if self._recording_past and self._recurrent_keep_steps > 0:
            seq_len = x.shape[-1]
            eff = max(0, seq_len - self._recurrent_keep_steps)
            st.conv_history = [hist[:, :, eff + i + 1 : eff + i + 1 + state_len].clone() for i in range(seq_len - eff)]
        st.conv_state = hist[:, :, -state_len:].contiguous()
        return hist

    # --- QSA KV & compression indexer API ---
    def get_qsa_query_offset(self, layer_idx: int) -> int:
        st = self.qsa_states.get(layer_idx)
        return st.seq_len if st is not None else 0

    def get_qsa_kv_length(self, layer_idx: int, new_tokens: int) -> int:
        return self.get_qsa_query_offset(layer_idx) + new_tokens

    def get_qsa_compression_tail(self, layer_idx: int) -> torch.Tensor | None:
        st = self.qsa_states.get(layer_idx)
        return st.compression_tail if st is not None else None

    def update_qsa_kv(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        st = self.qsa_states.setdefault(layer_idx, QSALayerState())
        head_dim = key_states.shape[-1]
        if self.kv_dtype == "nvfp4":
            k_packed = nvfp4_pack_kv(key_states)
            v_packed = nvfp4_pack_kv(value_states)
            if st.key_cache is None:
                st.key_cache = k_packed
                st.value_cache = v_packed
            else:
                st.key_cache = torch.cat([st.key_cache, k_packed], dim=2)
                st.value_cache = torch.cat([st.value_cache, v_packed], dim=2)
            st.seq_len = st.key_cache.shape[2]
            k_out = nvfp4_unpack_kv(st.key_cache, head_dim=head_dim, dtype=key_states.dtype)
            v_out = nvfp4_unpack_kv(st.value_cache, head_dim=head_dim, dtype=value_states.dtype)
            return k_out, v_out

        if st.key_cache is None:
            st.key_cache = key_states
            st.value_cache = value_states
        else:
            st.key_cache = torch.cat([st.key_cache, key_states], dim=2)
            st.value_cache = torch.cat([st.value_cache, value_states], dim=2)
        st.seq_len = st.key_cache.shape[2]
        return st.key_cache, st.value_cache

    def update_qsa_compressed_states(
        self,
        k_compressed: torch.Tensor,
        layer_idx: int,
        compression_mask: torch.Tensor,
        seq_length: int,
        group_size: int,
        tail: torch.Tensor,
        raw_states: torch.Tensor,
    ) -> torch.Tensor:
        st = self.qsa_states.setdefault(layer_idx, QSALayerState())
        if st.compressed_keys is None:
            st.compressed_keys = k_compressed
        else:
            counts = torch.atleast_2d(compression_mask[..., -(seq_length + 1) :])
            new_groups = int((counts[:, -1:] // group_size - counts[:, :1] // group_size).max().item())
            if new_groups > 0:
                st.compressed_keys = torch.cat(
                    [st.compressed_keys, k_compressed[:, :new_groups]], dim=1
                )
        st.compression_tail = tail
        st.raw_indexer_states = (
            raw_states if st.raw_indexer_states is None else torch.cat([st.raw_indexer_states, raw_states], dim=1)
        )
        return st.compressed_keys

    def crop(self, max_length: int, accept_offset_from_end: int | None = None) -> None:
        """Roll back all QSA, GDN, and PLE states to ``max_length`` tokens.

        ``accept_offset_from_end`` indexes into recorded GDN/PLE snapshots when
        rolling back after verifying ``1 + K`` speculative tokens.
        """
        ratio = self.config.indexer_compress_ratio
        for st in self.qsa_states.values():
            if st.key_cache is not None and st.key_cache.shape[2] > max_length:
                st.key_cache = st.key_cache[:, :, :max_length].contiguous()
                st.value_cache = st.value_cache[:, :, :max_length].contiguous()
                st.seq_len = max_length
                num_full_groups = max_length // ratio
                if st.compressed_keys is not None and st.compressed_keys.shape[1] > num_full_groups:
                    st.compressed_keys = st.compressed_keys[:, :num_full_groups].contiguous()
                if st.compression_tail is not None:
                    rem = max_length % ratio
                    st.compression_tail.zero_()
                    if rem > 0 and st.raw_indexer_states is not None and st.raw_indexer_states.shape[1] >= max_length:
                        start_r = num_full_groups * ratio
                        st.compression_tail[:, :rem].copy_(st.raw_indexer_states[:, start_r : start_r + rem])
                if st.raw_indexer_states is not None and st.raw_indexer_states.shape[1] > max_length:
                    st.raw_indexer_states = st.raw_indexer_states[:, :max_length].contiguous()

        if accept_offset_from_end is not None:
            for st in self.gdn_states.values():
                if st.recurrent_history:
                    idx = min(accept_offset_from_end, len(st.recurrent_history) - 1)
                    st.recurrent_state = st.recurrent_history[idx]
                    st.recurrent_history.clear()
                if st.conv_history:
                    idx = min(accept_offset_from_end, len(st.conv_history) - 1)
                    st.conv_state = st.conv_history[idx]
                    st.conv_history.clear()
            for st in self.ple_states.values():
                if st.conv_history:
                    idx = min(accept_offset_from_end, len(st.conv_history) - 1)
                    st.conv_state = st.conv_history[idx]
                    st.conv_history.clear()
                st.token_history.clear()
