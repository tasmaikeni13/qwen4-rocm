"""Native-resolution 27-layer Vision Transformer and 2x2 spatial merger for Qwen4."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Qwen4VisionConfig
from .rope import Qwen4VisionRotaryEmbedding, apply_rotary_pos_emb_vision


def _axis_taps_weights(
    index: torch.Tensor, size: torch.Tensor, side: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear align_corners=True axis resampling matching transformers' vision_utils."""
    src = index.to(torch.float32) * (side - 1) / torch.clamp(size - 1, min=1)
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1.0 - distance).clamp(min=0.0)
    return taps, weights


def compute_vision_interpolation(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    spatial_merge_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-patch bilinear gather indices and weights into ``pos_embed``."""
    device = grid_thw.device
    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum().item()), device=device) - starts) % (heights * widths)

    blocks_w = widths // spatial_merge_size
    in_col = within % spatial_merge_size
    in_row = (within // spatial_merge_size) % spatial_merge_size
    block_col = (within // (spatial_merge_size * spatial_merge_size)) % blocks_w
    block_row = within // (spatial_merge_size * spatial_merge_size * blocks_w)
    row = block_row * spatial_merge_size + in_row
    col = block_col * spatial_merge_size + in_col

    h_taps, h_w = _axis_taps_weights(row, heights, num_grid_per_side)
    w_taps, w_w = _axis_taps_weights(col, widths, num_grid_per_side)
    indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4)
    return indices, weights


def compute_vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Compute (h, w) axial RoPE coordinates in spatial-merge-block order."""
    device = grid_thw.device
    pos_list = []
    for t, h, w in grid_thw.tolist():
        hpos, wpos = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos = hpos.reshape(block_shape).transpose(1, 2).flatten()
        wpos = wpos.reshape(block_shape).transpose(1, 2).flatten()
        pos_list.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
    return torch.cat(pos_list, dim=0)


def compute_vision_cu_seqlens(grid_thw: torch.Tensor) -> torch.Tensor:
    seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


class VisionPatchEmbed(nn.Module):
    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel, stride=kernel, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
        return self.proj(x.to(dtype=self.proj.weight.dtype)).view(-1, self.embed_dim)


class VisionMLP(nn.Module):
    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionAttention(nn.Module):
    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=True)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        q = q.transpose(0, 1).unsqueeze(0)  # [1, H, seq_len, D]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if len(lengths) == 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=self.scaling)
        else:
            qs = torch.split(q, lengths, dim=2)
            ks = torch.split(k, lengths, dim=2)
            vs = torch.split(v, lengths, dim=2)
            out = torch.cat(
                [F.scaled_dot_product_attention(qi, ki, vi, is_causal=False, scale=self.scaling) for qi, ki, vi in zip(qs, ks, vs)],
                dim=2,
            )
        out = out.squeeze(0).transpose(0, 1).reshape(seq_len, -1).contiguous()
        return self.proj(out)


class VisionBlock(nn.Module):
    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = VisionAttention(config)
        self.mlp = VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class VisionPatchMerger(nn.Module):
    """Merge 2x2 spatial patch neighborhoods into language-width embeddings."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x).view(-1, self.hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class Qwen4VisionModel(nn.Module):
    """27-layer Qwen4 Vision Transformer producing merged multimodal tokens."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.num_grid_per_side = int(round(config.num_position_embeddings**0.5))

        self.patch_embed = VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.rotary_emb = Qwen4VisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([VisionBlock(config) for _ in range(config.depth)])
        self.merger = VisionPatchMerger(config)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        interp_idx, interp_w = compute_vision_interpolation(
            grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )
        position_ids = compute_vision_position_ids(grid_thw, self.spatial_merge_size)
        cu_seqlens = compute_vision_cu_seqlens(grid_thw)

        hidden_states = self.patch_embed(pixel_values)
        pos_embeds = (self.pos_embed(interp_idx) * interp_w[:, :, None]).sum(dim=1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for blk in self.blocks:
            hidden_states = blk(hidden_states, cu_seqlens, position_embeddings)

        return self.merger(hidden_states)
