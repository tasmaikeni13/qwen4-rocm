"""Rotary position embeddings for Qwen4 text (3-axis M-RoPE) and vision (2D axial RoPE)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Qwen4TextConfig, Qwen4VisionConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the trailing dimension into the negated first half."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply partial or full RoPE to query (and optionally key) tensors.

    Qwen4 QSA layers apply rotary embeddings only to the leading ``rotary_dim``
    channels (64 out of 256 when ``partial_rotary_factor=0.25``), leaving the
    remaining channels unrotated (``q_nope`` / ``k_nope``).
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rot = torch.cat([(q_rope * cos) + (rotate_half(q_rope) * sin), q_nope], dim=-1)

    if k is None:
        return q_rot

    k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
    k_rot = torch.cat([(k_rope * cos) + (rotate_half(k_rope) * sin), k_nope], dim=-1)
    return q_rot, k_rot


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply full 2D axial rotary embeddings in fp32 inside the vision encoder."""
    q_dtype, k_dtype = q.dtype, k.dtype
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    q_out = (q.float() * cos_f) + (rotate_half(q.float()) * sin_f)
    k_out = (k.float() * cos_f) + (rotate_half(k.float()) * sin_f)
    return q_out.to(q_dtype), k_out.to(k_dtype)


class Qwen4TextRotaryEmbedding(nn.Module):
    """Interleaved 3-axis M-RoPE for QSA and QSA-indexer heads.

    For text tokens all three axes (temporal, height, width) carry identical
    1D positions; for image patches the height and width axes step across row
    and column coordinates while temporal holds the image start position.
    Frequency channels are interleaved across (T, H, W) according to
    ``mrope_section`` (default ``[11, 11, 10]`` totaling 32 pairs = 64 dims).
    """

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.rotary_dim = config.rotary_dim
        self.mrope_section = list(config.mrope_section)
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _recompose_interleaved(self, freq: torch.Tensor) -> torch.Tensor:
        # Start with temporal axis across all slots, then overwrite interleaved H (offset 1) and W (offset 2) slots
        freqs_thw = freq[0].clone()
        for axis_idx, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[axis_idx] * 3
            freqs_thw[..., offset:length:3] = freq[axis_idx, ..., offset:length:3]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Accept [B, T], [1, B, T], [3, B, T], or [4, B, T] (taking the trailing 3 M-RoPE rows)
        if position_ids.ndim == 2:
            pos3 = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            pos3 = position_ids[1:]
        elif position_ids.shape[0] == 1:
            pos3 = position_ids.expand(3, -1, -1)
        else:
            pos3 = position_ids

        freqs = pos3[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        cos = self._recompose_interleaved(freqs.cos())
        sin = self._recompose_interleaved(freqs.sin())
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Qwen4VisionRotaryEmbedding(nn.Module):
    """2D axial rotary embedding for the vision encoder (head_dim = 72)."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.rope_theta = config.rope_theta
        spatial_dim = config.head_dim // 2
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [num_patches, 2] containing (h, w) coordinates
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        cos = freqs.cos().flatten(1)
        sin = freqs.sin().flatten(1)
        return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)
