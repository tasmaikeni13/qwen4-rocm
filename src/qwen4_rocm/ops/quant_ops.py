"""Quantization primitives: NVFP4 (E2M1 + block-16 E4M3 scale) KV cache & FP8 block dequant.

Because AMD MI300X (gfx942) has native FP8 tensor cores (E4M3FNUZ) and no
hardware FP4 tensor cores, packing QSA KV states into NVFP4 saves ~3.5x HBM3 KV
cache capacity for long contexts and unpacks on-the-fly during sparse attention.
"""

from __future__ import annotations

import torch

from .hip_loader import load_hip_kernels

# 16 representable FP4 E2M1 magnitudes/signs mapped by 4-bit unsigned code [0..15]
_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _float_to_e4m3_ieee_bytes(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round positive fp32 scales in [2^-9, 448] to IEEE E4M3 (e4m3fn) bytes and quantized fp32."""
    fp8 = scale.clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    return fp8.view(torch.uint8), fp8.to(torch.float32)


def nvfp4_pack_kv_reference(x: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., head_dim]`` BF16/FP16/FP32 tensor into uint8 ``[..., head_dim // 2 + head_dim // 16]``.

    Layout per row matches standard NVFP4 block-16 storage:
    - First ``head_dim // 2`` bytes: pairs of 4-bit E2M1 codes (low nibble = even index, high nibble = odd index).
    - Last ``head_dim // 16`` bytes: one E4M3FN scale per 16 elements.
    """
    head_dim = x.shape[-1]
    if head_dim % 16 != 0:
        raise ValueError(f"NVFP4 requires head_dim divisible by 16, got {head_dim}.")
    lead_shape = x.shape[:-1]
    x_f = x.reshape(-1, head_dim // 16, 16).float()
    abs_x = x_f.abs()
    amax = abs_x.amax(dim=-1)
    scale_bytes, scale_f = _float_to_e4m3_ieee_bytes(amax * (1.0 / 6.0))
    s = scale_f.unsqueeze(-1)

    # Round-to-nearest-even decision thresholds scaled by block scale s
    code = (
        (abs_x > 0.25 * s).to(torch.int32)
        + (abs_x >= 0.75 * s).to(torch.int32)
        + (abs_x > 1.25 * s).to(torch.int32)
        + (abs_x >= 1.75 * s).to(torch.int32)
        + (abs_x > 2.5 * s).to(torch.int32)
        + (abs_x >= 3.5 * s).to(torch.int32)
        + (abs_x > 5.0 * s).to(torch.int32)
    )
    sign = (x_f < 0).to(torch.int32)
    nibbles = (code | (sign << 3)).reshape(-1, head_dim // 2, 2)
    packed_vals = (nibbles[..., 0] | (nibbles[..., 1] << 4)).to(torch.uint8)
    packed = torch.cat([packed_vals, scale_bytes.reshape(-1, head_dim // 16)], dim=-1)
    return packed.reshape(*lead_shape, head_dim // 2 + head_dim // 16)


def nvfp4_unpack_kv_reference(packed: torch.Tensor, head_dim: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpack uint8 ``[..., head_dim // 2 + head_dim // 16]`` NVFP4 tensor back to ``[..., head_dim]``."""
    lead_shape = packed.shape[:-1]
    flat = packed.reshape(-1, head_dim // 2 + head_dim // 16)
    packed_vals = flat[:, : head_dim // 2]
    scale_bytes = flat[:, head_dim // 2 :]

    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed.device)
    lo = packed_vals & 0x0F
    hi = (packed_vals >> 4) & 0x0F
    vals = torch.stack([lut[lo.long()], lut[hi.long()]], dim=-1).reshape(-1, head_dim // 16, 16)
    scales = scale_bytes.view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    return (vals * scales).reshape(*lead_shape, head_dim).to(dtype)


def nvfp4_pack_kv(x: torch.Tensor) -> torch.Tensor:
    """Pack tensor into NVFP4 block-16 format, using gfx942 HIP kernel when available."""
    hip_mod = load_hip_kernels()
    if hip_mod is not None and hasattr(hip_mod, "nvfp4_pack_kv") and x.is_cuda:
        return hip_mod.nvfp4_pack_kv(x.contiguous())
    return nvfp4_pack_kv_reference(x)


def nvfp4_unpack_kv(packed: torch.Tensor, head_dim: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpack NVFP4 block-16 buffer back to BF16/FP16/FP32, using gfx942 HIP kernel when available."""
    hip_mod = load_hip_kernels()
    if hip_mod is not None and hasattr(hip_mod, "nvfp4_unpack_kv") and packed.is_cuda and dtype == torch.bfloat16:
        return hip_mod.nvfp4_unpack_kv(packed.contiguous(), head_dim)
    return nvfp4_unpack_kv_reference(packed, head_dim=head_dim, dtype=dtype)


def dequantize_fp8_block(
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 2D block-scaled FP8 weights ``[M, N]`` using ``weight_scale_inv``.

    Handles arbitrary shapes (even when M or N are not exact multiples of
    ``block_size``) and runs cleanly on gfx942 without requiring FP8 GEMM kernel
    dispatch for unsupported combinations.
    """
    m, n = weight_fp8.shape
    bm, bn = block_size
    pad_m = (bm - m % bm) % bm
    pad_n = (bn - n % bn) % bn
    w_f = weight_fp8.to(torch.float32)
    if pad_m or pad_n:
        w_f = torch.nn.functional.pad(w_f, (0, pad_n, 0, pad_m))
    gm, gn = w_f.shape[0] // bm, w_f.shape[1] // bn
    scales = weight_scale_inv.to(device=w_f.device, dtype=torch.float32)
    out = (w_f.view(gm, bm, gn, bn) * scales[:, None, :, None]).reshape(gm * bm, gn * bn)
    return out[:m, :n].to(out_dtype)
