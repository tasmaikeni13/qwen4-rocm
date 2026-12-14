#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include "gfx942_common.hiph"

namespace qwen4_hip {

namespace {

__device__ __constant__ float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

template <typename T>
__device__ __forceinline__ void load16_f32(const T* ptr, float (&vals)[16]);

template <>
__device__ __forceinline__ void load16_f32<at::BFloat16>(const at::BFloat16* ptr, float (&vals)[16]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL) {
        const uint4* vptr = reinterpret_cast<const uint4*>(ptr);
        uint4 v0 = vptr[0];
        uint4 v1 = vptr[1];
        const uint16_t* u0 = reinterpret_cast<const uint16_t*>(&v0);
        const uint16_t* u1 = reinterpret_cast<const uint16_t*>(&v1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = bf16_bits_to_float(u0[i]);
            vals[8 + i] = bf16_bits_to_float(u1[i]);
        }
    } else {
        const uint16_t* u = reinterpret_cast<const uint16_t*>(ptr);
#pragma unroll
        for (int i = 0; i < 16; ++i) vals[i] = bf16_bits_to_float(u[i]);
    }
}

template <>
__device__ __forceinline__ void load16_f32<float>(const float* ptr, float (&vals)[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) vals[i] = ptr[i];
}

__device__ __forceinline__ uint8_t quantize_e2m1_elem(float v, float s) {
    float av = fabsf(v);
    uint8_t code = static_cast<uint8_t>(av > 0.25f * s)
                 + static_cast<uint8_t>(av >= 0.75f * s)
                 + static_cast<uint8_t>(av > 1.25f * s)
                 + static_cast<uint8_t>(av >= 1.75f * s)
                 + static_cast<uint8_t>(av > 2.5f * s)
                 + static_cast<uint8_t>(av >= 3.5f * s)
                 + static_cast<uint8_t>(av > 5.0f * s);
    uint8_t sign = (v < 0.0f) ? 8U : 0U;
    return code | sign;
}

template <typename T>
__global__ void nvfp4_pack_kv_kernel(
    const T* __restrict__ in_ptr,
    uint8_t* __restrict__ out_ptr,
    int64_t total_groups,
    int64_t groups_per_row,
    int64_t packed_row_stride,
    int64_t vals_bytes_per_row
) {
    int64_t g_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_groups) return;

    int64_t row = g_idx / groups_per_row;
    int64_t g = g_idx - row * groups_per_row;

    float vals[16];
    load16_f32(in_ptr + g_idx * 16, vals);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax = fmaxf(amax, fabsf(vals[i]));
    }

    uint8_t scale_byte = 0;
    float scale_f = 0.0f;
    quantize_scale_e4m3fn(amax * (1.0f / 6.0f), scale_byte, scale_f);

    uint8_t* row_out = out_ptr + row * packed_row_stride;
    uint8_t* val_dst = row_out + g * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = quantize_e2m1_elem(vals[2 * i], scale_f);
        uint8_t hi = quantize_e2m1_elem(vals[2 * i + 1], scale_f);
        val_dst[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    row_out[vals_bytes_per_row + g] = scale_byte;
}

__global__ void nvfp4_unpack_kv_bf16_kernel(
    const uint8_t* __restrict__ packed,
    at::BFloat16* __restrict__ out,
    int64_t total_groups,
    int64_t groups_per_row,
    int64_t packed_row_stride,
    int64_t vals_bytes_per_row
) {
    int64_t g_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g_idx >= total_groups) return;

    int64_t row = g_idx / groups_per_row;
    int64_t g = g_idx - row * groups_per_row;

    const uint8_t* row_in = packed + row * packed_row_stride;
    const uint8_t* val_src = row_in + g * 8;
    float s = dequantize_e4m3fn_byte(row_in[vals_bytes_per_row + g]);

    at::BFloat16* dst = out + g_idx * 16;
    if ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) {
        uint4 v0, v1;
        uint16_t* u0 = reinterpret_cast<uint16_t*>(&v0);
        uint16_t* u1 = reinterpret_cast<uint16_t*>(&v1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t b0 = val_src[i];
            uint8_t b1 = val_src[4 + i];
            u0[2 * i] = float_to_bf16_bits_rne(kE2M1Lut[b0 & 0x0F] * s);
            u0[2 * i + 1] = float_to_bf16_bits_rne(kE2M1Lut[(b0 >> 4) & 0x0F] * s);
            u1[2 * i] = float_to_bf16_bits_rne(kE2M1Lut[b1 & 0x0F] * s);
            u1[2 * i + 1] = float_to_bf16_bits_rne(kE2M1Lut[(b1 >> 4) & 0x0F] * s);
        }
        uint4* dst_vec = reinterpret_cast<uint4*>(dst);
        dst_vec[0] = v0;
        dst_vec[1] = v1;
    } else {
        uint16_t* u = reinterpret_cast<uint16_t*>(dst);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t b = val_src[i];
            u[2 * i] = float_to_bf16_bits_rne(kE2M1Lut[b & 0x0F] * s);
            u[2 * i + 1] = float_to_bf16_bits_rne(kE2M1Lut[(b >> 4) & 0x0F] * s);
        }
    }
}

}  // namespace

torch::Tensor nvfp4_pack_kv(const torch::Tensor& x) {
    c10::DeviceGuard guard(x.device());
    auto x_c = x.contiguous();
    int64_t head_dim = x_c.size(-1);
    TORCH_CHECK(head_dim % 16 == 0, "NVFP4 pack requires head_dim divisible by 16, got ", head_dim);

    int64_t groups_per_row = head_dim / 16;
    int64_t vals_bytes_per_row = head_dim / 2;
    int64_t packed_row_stride = vals_bytes_per_row + groups_per_row;
    int64_t num_rows = x_c.numel() / head_dim;
    int64_t total_groups = num_rows * groups_per_row;

    auto out_shape = x_c.sizes().vec();
    out_shape.back() = packed_row_stride;
    auto out = torch::empty(out_shape, x_c.options().dtype(torch::kUInt8));
    if (total_groups == 0) return out;

    auto stream = at::hip::getCurrentHIPStream();
    int threads = 256;
    int blocks = static_cast<int>((total_groups + threads - 1) / threads);

    if (x_c.scalar_type() == torch::kBFloat16) {
        hipLaunchKernelGGL(
            (nvfp4_pack_kv_kernel<at::BFloat16>),
            dim3(blocks), dim3(threads), 0, stream,
            x_c.data_ptr<at::BFloat16>(), out.data_ptr<uint8_t>(),
            total_groups, groups_per_row, packed_row_stride, vals_bytes_per_row
        );
    } else {
        auto x_f = x_c.to(torch::kFloat32);
        hipLaunchKernelGGL(
            (nvfp4_pack_kv_kernel<float>),
            dim3(blocks), dim3(threads), 0, stream,
            x_f.data_ptr<float>(), out.data_ptr<uint8_t>(),
            total_groups, groups_per_row, packed_row_stride, vals_bytes_per_row
        );
    }
    return out;
}

torch::Tensor nvfp4_unpack_kv(const torch::Tensor& packed, int64_t head_dim) {
    c10::DeviceGuard guard(packed.device());
    TORCH_CHECK(head_dim % 16 == 0, "NVFP4 unpack requires head_dim divisible by 16, got ", head_dim);
    auto p_c = packed.contiguous();
    int64_t groups_per_row = head_dim / 16;
    int64_t vals_bytes_per_row = head_dim / 2;
    int64_t packed_row_stride = vals_bytes_per_row + groups_per_row;
    int64_t num_rows = p_c.numel() / packed_row_stride;
    int64_t total_groups = num_rows * groups_per_row;

    auto out_shape = p_c.sizes().vec();
    out_shape.back() = head_dim;
    auto out = torch::empty(out_shape, p_c.options().dtype(torch::kBFloat16));
    if (total_groups == 0) return out;

    auto stream = at::hip::getCurrentHIPStream();
    int threads = 256;
    int blocks = static_cast<int>((total_groups + threads - 1) / threads);
    hipLaunchKernelGGL(
        nvfp4_unpack_kv_bf16_kernel,
        dim3(blocks), dim3(threads), 0, stream,
        p_c.data_ptr<uint8_t>(), out.data_ptr<at::BFloat16>(),
        total_groups, groups_per_row, packed_row_stride, vals_bytes_per_row
    );
    return out;
}

}  // namespace qwen4_hip
