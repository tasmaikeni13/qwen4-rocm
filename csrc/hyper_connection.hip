#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <type_traits>
#include "gfx942_common.hiph"

namespace qwen4_hip {

namespace {

template <typename T>
__device__ __forceinline__ float load_as_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_as_f32<at::BFloat16>(const at::BFloat16* ptr, int64_t idx) {
    return bf16_bits_to_float(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

template <>
__device__ __forceinline__ float load_as_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <typename T>
__device__ __forceinline__ void store_from_f32(T* ptr, int64_t idx, float val);

template <>
__device__ __forceinline__ void store_from_f32<at::BFloat16>(at::BFloat16* ptr, int64_t idx, float val) {
    reinterpret_cast<uint16_t*>(ptr)[idx] = float_to_bf16_bits_rne(val);
}

template <>
__device__ __forceinline__ void store_from_f32<float>(float* ptr, int64_t idx, float val) {
    ptr[idx] = val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* lds_buf) {
    val = warp_reduce_sum(val);
    int lane = threadIdx.x & (kWaveSize - 1);
    int wave = threadIdx.x / kWaveSize;
    int num_waves = (blockDim.x + kWaveSize - 1) / kWaveSize;
    if (lane == 0) {
        lds_buf[wave] = val;
    }
    __syncthreads();
    float out = 0.0f;
    if (wave == 0) {
        out = (lane < num_waves) ? lds_buf[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) {
            lds_buf[0] = out;
        }
    }
    __syncthreads();
    return lds_buf[0];
}

template <typename T>
__device__ __forceinline__ void load_w8_as_f32(const T* ptr, int64_t base, float (&out)[8]);

template <>
__device__ __forceinline__ void load_w8_as_f32<at::BFloat16>(const at::BFloat16* ptr, int64_t base, float (&out)[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr + base) & 15ULL) == 0ULL) {
        uint4 pw = *reinterpret_cast<const uint4*>(ptr + base);
        const uint16_t* wu = reinterpret_cast<const uint16_t*>(&pw);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = 1.0f + bf16_bits_to_float(wu[i]);
    } else {
        const uint16_t* wu = reinterpret_cast<const uint16_t*>(ptr + base);
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = 1.0f + bf16_bits_to_float(wu[i]);
    }
}

template <>
__device__ __forceinline__ void load_w8_as_f32<float>(const float* ptr, int64_t base, float (&out)[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr + base) & 15ULL) == 0ULL) {
        const float4* p4 = reinterpret_cast<const float4*>(ptr + base);
        float4 a = p4[0], b = p4[1];
        out[0] = 1.0f + a.x; out[1] = 1.0f + a.y; out[2] = 1.0f + a.z; out[3] = 1.0f + a.w;
        out[4] = 1.0f + b.x; out[5] = 1.0f + b.y; out[6] = 1.0f + b.z; out[7] = 1.0f + b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = 1.0f + ptr[base + i];
    }
}

// Fast specialized kernel for H == 2048, BF16 inputs and BF16/FP32 weights:
// 256 threads each read 8 BF16 elements in a single 128-bit uint4 instruction,
// keeping the entire normalized vector in registers with zero second global read.
template <typename WeightT>
__global__ void hc_grouped_rmsnorm_fwd_bf16_2048_kernel(
    const at::BFloat16* __restrict__ x,
    const WeightT* __restrict__ weight,
    at::BFloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t num_rows,
    int64_t hc_count,
    float eps
) {
    constexpr int kHidden = 2048;

    int64_t row = blockIdx.x;
    int64_t stream = blockIdx.y;
    if (row >= num_rows || stream >= hc_count) return;

    int tid = threadIdx.x;
    int64_t row_base = (row * hc_count + stream) * kHidden;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x + row_base);
    uint4* out_vec = reinterpret_cast<uint4*>(out + row_base);

    uint4 packed_x = x_vec[tid];
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(&packed_x);

    float vals[8];
    float sq_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = bf16_bits_to_float(x_u16[i]);
        vals[i] = v;
        sq_sum += v * v;
    }

    __shared__ float lds[8];
    float total_sq = block_reduce_sum(sq_sum, lds);
    float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + eps);
    if (tid == 0) {
        inv_rms_out[row * hc_count + stream] = inv_rms;
    }

    float w_vals[8];
    load_w8_as_f32(weight, stream * kHidden + tid * 8, w_vals);

    uint4 packed_out;
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(&packed_out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_u16[i] = float_to_bf16_bits_rne(vals[i] * inv_rms * w_vals[i]);
    }
    out_vec[tid] = packed_out;
}

template <typename ActT, typename WeightT>
__global__ void hc_grouped_rmsnorm_fwd_generic_kernel(
    const ActT* __restrict__ x,
    const WeightT* __restrict__ weight,
    ActT* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size,
    float eps
) {
    int64_t row = blockIdx.x;
    int64_t stream = blockIdx.y;
    if (row >= num_rows || stream >= hc_count) return;

    int tid = threadIdx.x;
    int64_t row_base = (row * hc_count + stream) * hidden_size;
    float sq_sum = 0.0f;
    for (int64_t col = tid; col < hidden_size; col += blockDim.x) {
        float v = load_as_f32(x, row_base + col);
        sq_sum += v * v;
    }

    __shared__ float lds[16];
    float total_sq = block_reduce_sum(sq_sum, lds);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    if (tid == 0) {
        inv_rms_out[row * hc_count + stream] = inv_rms;
    }

    int64_t w_base = stream * hidden_size;
    for (int64_t col = tid; col < hidden_size; col += blockDim.x) {
        float v = load_as_f32(x, row_base + col);
        float w = 1.0f + load_as_f32(weight, w_base + col);
        store_from_f32(out, row_base + col, v * inv_rms * w);
    }
}

// Persistent row-chunked backward kernel for H == 2048 BF16:
// keeps weight[stream, tid*8 .. +7] pinned in registers across rows and writes
// partial gw once per block into workspace (avoiding global atomics).
template <typename WeightT>
__global__ __launch_bounds__(256) void hc_grouped_rmsnorm_bwd_bf16_2048_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ x,
    const WeightT* __restrict__ weight,
    const float* __restrict__ inv_rms,
    at::BFloat16* __restrict__ gx,
    float* __restrict__ partial_gw,
    int64_t num_rows,
    int64_t hc_count
) {
    constexpr int kHidden = 2048;
    int tid = threadIdx.x;
    int64_t stream = blockIdx.y;
    int64_t row_stride = gridDim.x;
    int64_t w_base = stream * kHidden + tid * 8;

    float w_vals[8];
    float dw_acc[8] = {0.0f};
    load_w8_as_f32(weight, w_base, w_vals);

    __shared__ float lds[8];
    for (int64_t row = blockIdx.x; row < num_rows; row += row_stride) {
        float inv = inv_rms[row * hc_count + stream];
        int64_t row_base = (row * hc_count + stream) * kHidden;

        uint4 packed_x = reinterpret_cast<const uint4*>(x + row_base)[tid];
        uint4 packed_g = reinterpret_cast<const uint4*>(grad_out + row_base)[tid];
        const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(&packed_x);
        const uint16_t* g_u16 = reinterpret_cast<const uint16_t*>(&packed_g);

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float gf = bf16_bits_to_float(g_u16[i]);
            float xh = bf16_bits_to_float(x_u16[i]) * inv;
            dw_acc[i] += gf * xh;
            dot += (gf * w_vals[i]) * xh;
        }

        float dot_mean = block_reduce_sum(dot, lds) * (1.0f / static_cast<float>(kHidden));
        uint4 packed_gx;
        uint16_t* gx_u16 = reinterpret_cast<uint16_t*>(&packed_gx);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float gf = bf16_bits_to_float(g_u16[i]);
            float xh = bf16_bits_to_float(x_u16[i]) * inv;
            gx_u16[i] = float_to_bf16_bits_rne(inv * (gf * w_vals[i] - xh * dot_mean));
        }
        reinterpret_cast<uint4*>(gx + row_base)[tid] = packed_gx;
    }

    float* p_out = partial_gw + (blockIdx.x * hc_count + stream) * kHidden + tid * 8;
    *reinterpret_cast<float4*>(p_out + 0) = make_float4(dw_acc[0], dw_acc[1], dw_acc[2], dw_acc[3]);
    *reinterpret_cast<float4*>(p_out + 4) = make_float4(dw_acc[4], dw_acc[5], dw_acc[6], dw_acc[7]);
}

template <typename ActT, typename WeightT>
__global__ void hc_grouped_rmsnorm_bwd_generic_kernel(
    const ActT* __restrict__ grad_out,
    const ActT* __restrict__ x,
    const WeightT* __restrict__ weight,
    const float* __restrict__ inv_rms,
    ActT* __restrict__ gx,
    float* __restrict__ partial_gw,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int tid = threadIdx.x;
    int64_t stream = blockIdx.y;
    int64_t w_base = stream * hidden_size;
    __shared__ float lds[16];

    for (int64_t row = blockIdx.x; row < num_rows; row += gridDim.x) {
        float inv = inv_rms[row * hc_count + stream];
        int64_t row_base = (row * hc_count + stream) * hidden_size;

        float dot = 0.0f;
        for (int64_t col = tid; col < hidden_size; col += blockDim.x) {
            float gf = load_as_f32(grad_out, row_base + col);
            float xh = load_as_f32(x, row_base + col) * inv;
            float w = 1.0f + load_as_f32(weight, w_base + col);
            dot += gf * w * xh;
        }
        float dot_mean = block_reduce_sum(dot, lds) / static_cast<float>(hidden_size);

        for (int64_t col = tid; col < hidden_size; col += blockDim.x) {
            float gf = load_as_f32(grad_out, row_base + col);
            float xh = load_as_f32(x, row_base + col) * inv;
            float w = 1.0f + load_as_f32(weight, w_base + col);
            store_from_f32(gx, row_base + col, inv * (gf * w - xh * dot_mean));
            partial_gw[(blockIdx.x * hc_count + stream) * hidden_size + col] += gf * xh;
        }
    }
}

template <typename WeightT>
__global__ __launch_bounds__(128) void reduce_partial_gw_vec4_kernel(
    const float* __restrict__ partial_gw,
    WeightT* __restrict__ gw,
    int64_t num_chunks,
    int64_t vec_cols
) {
    int tx = threadIdx.x;  // 0..3 (4 float4 columns = 16 floats per block)
    int ty = threadIdx.y;  // 0..31 (32 parallel chunk lanes)
    int64_t vcol = static_cast<int64_t>(blockIdx.x) * 4 + tx;
    bool valid = (vcol < vec_cols);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        const float4* __restrict__ p4 = reinterpret_cast<const float4*>(partial_gw);
        for (int64_t c = ty; c < num_chunks; c += 32) {
            float4 v = p4[c * vec_cols + vcol];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
    }

    __shared__ float4 lds[32][5];
    lds[ty][tx] = acc;
    __syncthreads();

    if (ty < 8) {
        float4 s = lds[ty][tx];
        float4 s1 = lds[ty + 8][tx];
        float4 s2 = lds[ty + 16][tx];
        float4 s3 = lds[ty + 24][tx];
        lds[ty][tx] = make_float4(
            s.x + s1.x + s2.x + s3.x,
            s.y + s1.y + s2.y + s3.y,
            s.z + s1.z + s2.z + s3.z,
            s.w + s1.w + s2.w + s3.w
        );
    }
    __syncthreads();

    if (ty == 0 && valid) {
        float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 t = lds[i][tx];
            total.x += t.x;
            total.y += t.y;
            total.z += t.z;
            total.w += t.w;
        }
        int64_t base_col = vcol * 4;
        if constexpr (std::is_same_v<WeightT, at::BFloat16>) {
            uint16_t bits[4];
            bits[0] = float_to_bf16_bits_rne(total.x);
            bits[1] = float_to_bf16_bits_rne(total.y);
            bits[2] = float_to_bf16_bits_rne(total.z);
            bits[3] = float_to_bf16_bits_rne(total.w);
            *reinterpret_cast<uint2*>(gw + base_col) = *reinterpret_cast<const uint2*>(bits);
        } else {
            *reinterpret_cast<float4*>(gw + base_col) = total;
        }
    }
}

template <typename WeightT>
__global__ void reduce_partial_gw_kernel(
    const float* __restrict__ partial_gw,
    WeightT* __restrict__ gw,
    int64_t num_chunks,
    int64_t total_cols
) {
    int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= total_cols) return;
    float acc = 0.0f;
    for (int64_t c = 0; c < num_chunks; ++c) {
        acc += partial_gw[c * total_cols + col];
    }
    store_from_f32(gw, col, acc);
}

// Gate mix kernels: y[r, c] = mean_s(sigmoid(g[r, s, c]) * x[r, s, c])
__global__ __launch_bounds__(128) void hc_gate_mix_fwd_bf16_vec4_hc4_kernel(
    const at::BFloat16* __restrict__ x_normed,
    const at::BFloat16* __restrict__ gate_logits,
    at::BFloat16* __restrict__ out,
    int64_t num_vec4
) {
    int64_t vcol = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    if (vcol >= num_vec4) return;
    int64_t row = blockIdx.y;
    int64_t base = row * 4 * num_vec4 + vcol;

    const uint2* __restrict__ x2 = reinterpret_cast<const uint2*>(x_normed) + base;
    const uint2* __restrict__ g2 = reinterpret_cast<const uint2*>(gate_logits) + base;
    uint2 px0 = x2[0 * num_vec4], pg0 = g2[0 * num_vec4];
    uint2 px1 = x2[1 * num_vec4], pg1 = g2[1 * num_vec4];
    uint2 px2 = x2[2 * num_vec4], pg2 = g2[2 * num_vec4];
    uint2 px3 = x2[3 * num_vec4], pg3 = g2[3 * num_vec4];

    const uint2 px_arr[4] = {px0, px1, px2, px3};
    const uint2 pg_arr[4] = {pg0, pg1, pg2, pg3};
    float acc[4] = {0.0f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float x0, x1, x2f, x3, g0, g1, g2f, g3;
        bf16x2_bits_to_f32x2(px_arr[s].x, x0, x1);
        bf16x2_bits_to_f32x2(px_arr[s].y, x2f, x3);
        bf16x2_bits_to_f32x2(pg_arr[s].x, g0, g1);
        bf16x2_bits_to_f32x2(pg_arr[s].y, g2f, g3);
        acc[0] += fast_sigmoid_f32(g0) * x0;
        acc[1] += fast_sigmoid_f32(g1) * x1;
        acc[2] += fast_sigmoid_f32(g2f) * x2f;
        acc[3] += fast_sigmoid_f32(g3) * x3;
    }

    uint2 po;
    po.x = f32x2_to_bf16x2_bits_rne(acc[0] * 0.25f, acc[1] * 0.25f);
    po.y = f32x2_to_bf16x2_bits_rne(acc[2] * 0.25f, acc[3] * 0.25f);
    reinterpret_cast<uint2*>(out)[row * num_vec4 + vcol] = po;
}

__global__ __launch_bounds__(256) void hc_gate_mix_fwd_bf16_vec8_kernel(
    const at::BFloat16* __restrict__ x_normed,
    const at::BFloat16* __restrict__ gate_logits,
    at::BFloat16* __restrict__ out,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t num_vec = hidden_size >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_vecs = num_rows * num_vec;
    if (idx >= total_vecs) return;

    int64_t row = idx / num_vec;
    int64_t vcol = idx - row * num_vec;
    float inv_hc = 1.0f / static_cast<float>(hc_count);

    float acc[8] = {0.0f};
    for (int64_t s = 0; s < hc_count; ++s) {
        int64_t off = (row * hc_count + s) * num_vec + vcol;
        uint4 px = reinterpret_cast<const uint4*>(x_normed)[off];
        uint4 pg = reinterpret_cast<const uint4*>(gate_logits)[off];
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&px);
        const uint32_t* gw = reinterpret_cast<const uint32_t*>(&pg);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float x0, x1, g0, g1;
            bf16x2_bits_to_f32x2(xw[p], x0, x1);
            bf16x2_bits_to_f32x2(gw[p], g0, g1);
            acc[2 * p] += fast_sigmoid_f32(g0) * x0;
            acc[2 * p + 1] += fast_sigmoid_f32(g1) * x1;
        }
    }

    uint4 po;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&po);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        ow[p] = f32x2_to_bf16x2_bits_rne(acc[2 * p] * inv_hc, acc[2 * p + 1] * inv_hc);
    }
    reinterpret_cast<uint4*>(out)[idx] = po;
}

template <typename ActT>
__global__ void hc_gate_mix_fwd_generic_kernel(
    const ActT* __restrict__ x_normed,
    const ActT* __restrict__ gate_logits,
    ActT* __restrict__ out,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_rows * hidden_size;
    if (idx >= total) return;

    int64_t row = idx / hidden_size;
    int64_t col = idx - row * hidden_size;
    float acc = 0.0f;
    for (int64_t s = 0; s < hc_count; ++s) {
        int64_t off = (row * hc_count + s) * hidden_size + col;
        float gf = load_as_f32(gate_logits, off);
        float sig = 1.0f / (1.0f + expf(-gf));
        acc += sig * load_as_f32(x_normed, off);
    }
    store_from_f32(out, idx, acc / static_cast<float>(hc_count));
}

__device__ __forceinline__ void hc_gate_mix_bwd_pair(
    float go0,
    float go1,
    uint32_t x_packed,
    uint32_t g_packed,
    uint32_t& out_gx,
    uint32_t& out_gg
) {
    float x0, x1, g0, g1;
    bf16x2_bits_to_f32x2(x_packed, x0, x1);
    bf16x2_bits_to_f32x2(g_packed, g0, g1);
    float s0 = fast_sigmoid_f32(g0);
    float s1 = fast_sigmoid_f32(g1);
    float gs0 = go0 * s0;
    float gs1 = go1 * s1;
    out_gx = f32x2_to_bf16x2_bits_rne(gs0, gs1);
    out_gg = f32x2_to_bf16x2_bits_rne(gs0 * (1.0f - s0) * x0, gs1 * (1.0f - s1) * x1);
}

template <typename VecT, int kPairs, int kMaxThreads>
__global__ __launch_bounds__(kMaxThreads) void hc_gate_mix_bwd_bf16_lds_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ x_normed,
    const at::BFloat16* __restrict__ gate_logits,
    at::BFloat16* __restrict__ gx,
    at::BFloat16* __restrict__ gg,
    int64_t num_vec,
    int64_t hc_count,
    float inv_hc
) {
    __shared__ VecT sgrad[kWaveSize];
    int tx = threadIdx.x;
    int64_t vcol = static_cast<int64_t>(blockIdx.x) * kWaveSize + tx;
    int64_t s = threadIdx.y;
    int64_t row = blockIdx.y;
    int64_t idx = (row * hc_count + s) * num_vec + vcol;

    VecT px{}, pg{};
    if (vcol < num_vec) {
        if (s == 0) {
            sgrad[tx] = reinterpret_cast<const VecT*>(grad_out)[row * num_vec + vcol];
        }
        px = reinterpret_cast<const VecT*>(x_normed)[idx];
        pg = reinterpret_cast<const VecT*>(gate_logits)[idx];
    }
    __syncthreads();
    if (vcol >= num_vec) return;

    VecT pgrad = sgrad[tx];
    const uint32_t* rw = reinterpret_cast<const uint32_t*>(&pgrad);
    const uint32_t* ixw = reinterpret_cast<const uint32_t*>(&px);
    const uint32_t* igw = reinterpret_cast<const uint32_t*>(&pg);

    VecT ogx, ogg;
    uint32_t* xw = reinterpret_cast<uint32_t*>(&ogx);
    uint32_t* gw = reinterpret_cast<uint32_t*>(&ogg);
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        float go0, go1;
        bf16x2_bits_to_f32x2(rw[p], go0, go1);
        hc_gate_mix_bwd_pair(go0 * inv_hc, go1 * inv_hc, ixw[p], igw[p], xw[p], gw[p]);
    }
    reinterpret_cast<VecT*>(gx)[idx] = ogx;
    reinterpret_cast<VecT*>(gg)[idx] = ogg;
}

__global__ __launch_bounds__(256) void hc_gate_mix_bwd_bf16_vec8_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ x_normed,
    const at::BFloat16* __restrict__ gate_logits,
    at::BFloat16* __restrict__ gx,
    at::BFloat16* __restrict__ gg,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t num_vec = hidden_size >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_vecs = num_rows * num_vec;
    if (idx >= total_vecs) return;

    int64_t row = idx / num_vec;
    int64_t vcol = idx - row * num_vec;
    float inv_hc = 1.0f / static_cast<float>(hc_count);

    uint4 pgrad = reinterpret_cast<const uint4*>(grad_out)[idx];
    const uint32_t* rw = reinterpret_cast<const uint32_t*>(&pgrad);
    float go[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float a, b;
        bf16x2_bits_to_f32x2(rw[p], a, b);
        go[2 * p] = a * inv_hc;
        go[2 * p + 1] = b * inv_hc;
    }

    for (int64_t s = 0; s < hc_count; ++s) {
        int64_t off = (row * hc_count + s) * num_vec + vcol;
        uint4 px = reinterpret_cast<const uint4*>(x_normed)[off];
        uint4 pg = reinterpret_cast<const uint4*>(gate_logits)[off];
        const uint32_t* ixw = reinterpret_cast<const uint32_t*>(&px);
        const uint32_t* igw = reinterpret_cast<const uint32_t*>(&pg);

        uint4 ogx, ogg;
        uint32_t* xw = reinterpret_cast<uint32_t*>(&ogx);
        uint32_t* gw = reinterpret_cast<uint32_t*>(&ogg);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            hc_gate_mix_bwd_pair(go[2 * p], go[2 * p + 1], ixw[p], igw[p], xw[p], gw[p]);
        }
        reinterpret_cast<uint4*>(gx)[off] = ogx;
        reinterpret_cast<uint4*>(gg)[off] = ogg;
    }
}

template <typename ActT>
__global__ void hc_gate_mix_bwd_generic_kernel(
    const ActT* __restrict__ grad_out,
    const ActT* __restrict__ x_normed,
    const ActT* __restrict__ gate_logits,
    ActT* __restrict__ gx,
    ActT* __restrict__ gg,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_rows * hidden_size;
    if (idx >= total) return;

    int64_t row = idx / hidden_size;
    int64_t col = idx - row * hidden_size;
    float go = load_as_f32(grad_out, idx) / static_cast<float>(hc_count);
    for (int64_t s = 0; s < hc_count; ++s) {
        int64_t off = (row * hc_count + s) * hidden_size + col;
        float xf = load_as_f32(x_normed, off);
        float gf = load_as_f32(gate_logits, off);
        float sig = 1.0f / (1.0f + expf(-gf));
        float gs = go * sig;
        store_from_f32(gx, off, gs);
        store_from_f32(gg, off, gs * (1.0f - sig) * xf);
    }
}

// Combine forward: out[r, s, c] = hyper[r, s, c] + block[r, c] * inj[r, s]
__global__ void hc_combine_fwd_bf16_vec8_kernel(
    const at::BFloat16* __restrict__ hyper_input,
    const at::BFloat16* __restrict__ block_output,
    const at::BFloat16* __restrict__ inj_weights,
    at::BFloat16* __restrict__ out,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t num_vec = hidden_size >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_vecs = num_rows * num_vec;
    if (idx >= total_vecs) return;

    int64_t row = idx / num_vec;
    int64_t vcol = idx - row * num_vec;
    uint4 pblk = reinterpret_cast<const uint4*>(block_output)[idx];
    const uint16_t* bu = reinterpret_cast<const uint16_t*>(&pblk);
    float bvals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bvals[i] = bf16_bits_to_float(bu[i]);
    }

    for (int64_t s = 0; s < hc_count; ++s) {
        float w = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(inj_weights)[row * hc_count + s]);
        int64_t off = (row * hc_count + s) * num_vec + vcol;
        uint4 ph = reinterpret_cast<const uint4*>(hyper_input)[off];
        const uint16_t* hu = reinterpret_cast<const uint16_t*>(&ph);
        uint4 po;
        uint16_t* ou = reinterpret_cast<uint16_t*>(&po);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ou[i] = float_to_bf16_bits_rne(bf16_bits_to_float(hu[i]) + bvals[i] * w);
        }
        reinterpret_cast<uint4*>(out)[off] = po;
    }
}

template <typename ActT>
__global__ void hc_combine_fwd_generic_kernel(
    const ActT* __restrict__ hyper_input,
    const ActT* __restrict__ block_output,
    const ActT* __restrict__ inj_weights,
    ActT* __restrict__ out,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_rows * hidden_size;
    if (idx >= total) return;

    int64_t row = idx / hidden_size;
    int64_t col = idx - row * hidden_size;
    float bv = load_as_f32(block_output, idx);
    for (int64_t s = 0; s < hc_count; ++s) {
        float w = load_as_f32(inj_weights, row * hc_count + s);
        int64_t off = (row * hc_count + s) * hidden_size + col;
        store_from_f32(out, off, load_as_f32(hyper_input, off) + bv * w);
    }
}

// Combine backward: one block per row computes grad_block and reduces grad_inj across H
__global__ void hc_combine_bwd_bf16_2048_kernel(
    const at::BFloat16* __restrict__ grad_out,
    const at::BFloat16* __restrict__ block_output,
    const at::BFloat16* __restrict__ inj_weights,
    at::BFloat16* __restrict__ grad_block,
    at::BFloat16* __restrict__ grad_inj,
    int64_t num_rows,
    int64_t hc_count
) {
    constexpr int kHidden = 2048;
    int64_t row = blockIdx.x;
    if (row >= num_rows) return;
    int tid = threadIdx.x;

    uint4 pblk = reinterpret_cast<const uint4*>(block_output + row * kHidden)[tid];
    const uint16_t* bu = reinterpret_cast<const uint16_t*>(&pblk);
    float bvals[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bvals[i] = bf16_bits_to_float(bu[i]);
    }

    float gb_acc[8] = {0.0f};
    __shared__ float lds[8];
    for (int64_t s = 0; s < hc_count; ++s) {
        float w = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(inj_weights)[row * hc_count + s]);
        uint4 pg = reinterpret_cast<const uint4*>(grad_out + (row * hc_count + s) * kHidden)[tid];
        const uint16_t* gu = reinterpret_cast<const uint16_t*>(&pg);
        float gin_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float gf = bf16_bits_to_float(gu[i]);
            gb_acc[i] += gf * w;
            gin_sum += gf * bvals[i];
        }
        float total_gin = block_reduce_sum(gin_sum, lds);
        if (tid == 0) {
            reinterpret_cast<uint16_t*>(grad_inj)[row * hc_count + s] = float_to_bf16_bits_rne(total_gin);
        }
    }

    uint4 pgb;
    uint16_t* gbu = reinterpret_cast<uint16_t*>(&pgb);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        gbu[i] = float_to_bf16_bits_rne(gb_acc[i]);
    }
    reinterpret_cast<uint4*>(grad_block + row * kHidden)[tid] = pgb;
}

template <typename ActT>
__global__ void hc_combine_bwd_generic_kernel(
    const ActT* __restrict__ grad_out,
    const ActT* __restrict__ block_output,
    const ActT* __restrict__ inj_weights,
    ActT* __restrict__ grad_block,
    ActT* __restrict__ grad_inj,
    int64_t num_rows,
    int64_t hc_count,
    int64_t hidden_size
) {
    int64_t row = blockIdx.x;
    if (row >= num_rows) return;
    int tid = threadIdx.x;
    __shared__ float lds[16];

    for (int64_t col = tid; col < hidden_size; col += blockDim.x) {
        float gb = 0.0f;
        for (int64_t s = 0; s < hc_count; ++s) {
            float w = load_as_f32(inj_weights, row * hc_count + s);
            float gf = load_as_f32(grad_out, (row * hc_count + s) * hidden_size + col);
            gb += gf * w;
        }
        store_from_f32(grad_block, row * hidden_size + col, gb);
    }

    for (int64_t s = 0; s < hc_count; ++s) {
        float acc = 0.0f;
        for (int64_t col = tid; col < hidden_size; col += blockDim.x) {
            float gf = load_as_f32(grad_out, (row * hc_count + s) * hidden_size + col);
            float bv = load_as_f32(block_output, row * hidden_size + col);
            acc += gf * bv;
        }
        float tot = block_reduce_sum(acc, lds);
        if (tid == 0) {
            store_from_f32(grad_inj, row * hc_count + s, tot);
        }
    }
}

bool is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

bool is_8b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> hc_grouped_rmsnorm_fwd(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    int64_t hc_count,
    int64_t hidden_size,
    double eps
) {
    c10::DeviceGuard guard(x.device());
    auto x_c = x.contiguous();
    auto w_c = weight.contiguous();
    int64_t num_rows = x_c.numel() / (hc_count * hidden_size);

    auto out = torch::empty_like(x_c);
    auto inv_shape = x_c.sizes().vec();
    inv_shape.back() = hc_count;
    auto inv_rms = torch::empty(inv_shape, x_c.options().dtype(torch::kFloat32));

    auto stream = at::hip::getCurrentHIPStream();
    dim3 grid(static_cast<unsigned int>(num_rows), static_cast<unsigned int>(hc_count));

    if (x_c.scalar_type() == torch::kBFloat16 && hidden_size == 2048 && is_16b_aligned(x_c.data_ptr()) && is_16b_aligned(out.data_ptr())) {
        if (w_c.scalar_type() == torch::kBFloat16) {
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_fwd_bf16_2048_kernel<at::BFloat16>),
                grid, dim3(256), 0, stream,
                x_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
                out.data_ptr<at::BFloat16>(), inv_rms.data_ptr<float>(),
                num_rows, hc_count, static_cast<float>(eps)
            );
        } else {
            auto w_f = w_c.to(torch::kFloat32);
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_fwd_bf16_2048_kernel<float>),
                grid, dim3(256), 0, stream,
                x_c.data_ptr<at::BFloat16>(), w_f.data_ptr<float>(),
                out.data_ptr<at::BFloat16>(), inv_rms.data_ptr<float>(),
                num_rows, hc_count, static_cast<float>(eps)
            );
        }
    } else {
        int threads = 256;
        if (x_c.scalar_type() == torch::kBFloat16) {
            auto w_f = w_c.to(torch::kFloat32);
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_fwd_generic_kernel<at::BFloat16, float>),
                grid, dim3(threads), 0, stream,
                x_c.data_ptr<at::BFloat16>(), w_f.data_ptr<float>(),
                out.data_ptr<at::BFloat16>(), inv_rms.data_ptr<float>(),
                num_rows, hc_count, hidden_size, static_cast<float>(eps)
            );
        } else {
            auto x_f = x_c.to(torch::kFloat32);
            auto w_f = w_c.to(torch::kFloat32);
            auto out_f = (x_c.scalar_type() == torch::kFloat32) ? out : torch::empty_like(x_f);
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_fwd_generic_kernel<float, float>),
                grid, dim3(threads), 0, stream,
                x_f.data_ptr<float>(), w_f.data_ptr<float>(),
                out_f.data_ptr<float>(), inv_rms.data_ptr<float>(),
                num_rows, hc_count, hidden_size, static_cast<float>(eps)
            );
            if (x_c.scalar_type() != torch::kFloat32) out = out_f.to(x_c.scalar_type());
        }
    }
    return {out, inv_rms};
}

std::tuple<torch::Tensor, torch::Tensor> hc_grouped_rmsnorm_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& inv_rms,
    int64_t hc_count,
    int64_t hidden_size
) {
    c10::DeviceGuard guard(x.device());
    auto g_c = grad_out.contiguous();
    auto x_c = x.contiguous();
    auto w_c = weight.contiguous();
    auto inv_c = inv_rms.to(torch::kFloat32).contiguous();
    int64_t num_rows = x_c.numel() / (hc_count * hidden_size);
    int64_t total_cols = hc_count * hidden_size;

    auto gx = torch::empty_like(x_c);
    auto gw = torch::empty_like(w_c);
    bool fast_2048 = (
        x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 &&
        hidden_size == 2048 && is_16b_aligned(x_c.data_ptr()) &&
        is_16b_aligned(g_c.data_ptr()) && is_16b_aligned(gx.data_ptr())
    );
    int64_t num_chunks = fast_2048
        ? std::min<int64_t>(256, std::max<int64_t>(1, (num_rows + 7) / 8))
        : std::min<int64_t>(64, std::max<int64_t>(1, num_rows));
    auto partial_gw = fast_2048
        ? torch::empty({num_chunks, total_cols}, x_c.options().dtype(torch::kFloat32))
        : torch::zeros({num_chunks, total_cols}, x_c.options().dtype(torch::kFloat32));

    auto stream = at::hip::getCurrentHIPStream();
    dim3 grid(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(hc_count));

    if (fast_2048) {
        if (w_c.scalar_type() == torch::kBFloat16) {
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_bwd_bf16_2048_kernel<at::BFloat16>),
                grid, dim3(256), 0, stream,
                g_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(),
                w_c.data_ptr<at::BFloat16>(), inv_c.data_ptr<float>(),
                gx.data_ptr<at::BFloat16>(), partial_gw.data_ptr<float>(),
                num_rows, hc_count
            );
        } else {
            auto w_f = w_c.to(torch::kFloat32);
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_bwd_bf16_2048_kernel<float>),
                grid, dim3(256), 0, stream,
                g_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(),
                w_f.data_ptr<float>(), inv_c.data_ptr<float>(),
                gx.data_ptr<at::BFloat16>(), partial_gw.data_ptr<float>(),
                num_rows, hc_count
            );
        }
    } else {
        auto w_f = w_c.to(torch::kFloat32);
        if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16) {
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_bwd_generic_kernel<at::BFloat16, float>),
                grid, dim3(256), 0, stream,
                g_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(),
                w_f.data_ptr<float>(), inv_c.data_ptr<float>(),
                gx.data_ptr<at::BFloat16>(), partial_gw.data_ptr<float>(),
                num_rows, hc_count, hidden_size
            );
        } else {
            auto g_f = g_c.to(torch::kFloat32);
            auto x_f = x_c.to(torch::kFloat32);
            auto gx_f = (x_c.scalar_type() == torch::kFloat32) ? gx : torch::empty_like(x_f);
            hipLaunchKernelGGL(
                (hc_grouped_rmsnorm_bwd_generic_kernel<float, float>),
                grid, dim3(256), 0, stream,
                g_f.data_ptr<float>(), x_f.data_ptr<float>(),
                w_f.data_ptr<float>(), inv_c.data_ptr<float>(),
                gx_f.data_ptr<float>(), partial_gw.data_ptr<float>(),
                num_rows, hc_count, hidden_size
            );
            if (x_c.scalar_type() != torch::kFloat32) gx = gx_f.to(x_c.scalar_type());
        }
    }

    bool use_vec4_red = (total_cols % 4) == 0 && is_16b_aligned(partial_gw.data_ptr());
    if (use_vec4_red) {
        int64_t vec_cols = total_cols / 4;
        int red_blocks = static_cast<int>((vec_cols + 3) / 4);
        dim3 red_blk(4, 32);
        if (w_c.scalar_type() == torch::kBFloat16) {
            hipLaunchKernelGGL(
                (reduce_partial_gw_vec4_kernel<at::BFloat16>),
                dim3(red_blocks), red_blk, 0, stream,
                partial_gw.data_ptr<float>(), gw.data_ptr<at::BFloat16>(), num_chunks, vec_cols
            );
        } else {
            auto gw_f = (w_c.scalar_type() == torch::kFloat32) ? gw : torch::empty({total_cols}, w_c.options().dtype(torch::kFloat32));
            hipLaunchKernelGGL(
                (reduce_partial_gw_vec4_kernel<float>),
                dim3(red_blocks), red_blk, 0, stream,
                partial_gw.data_ptr<float>(), gw_f.data_ptr<float>(), num_chunks, vec_cols
            );
            if (w_c.scalar_type() != torch::kFloat32) gw = gw_f.to(w_c.scalar_type());
        }
    } else {
        int red_threads = 256;
        int red_blocks = static_cast<int>((total_cols + red_threads - 1) / red_threads);
        if (w_c.scalar_type() == torch::kBFloat16) {
            hipLaunchKernelGGL(
                (reduce_partial_gw_kernel<at::BFloat16>),
                dim3(red_blocks), dim3(red_threads), 0, stream,
                partial_gw.data_ptr<float>(), gw.data_ptr<at::BFloat16>(), num_chunks, total_cols
            );
        } else {
            auto gw_f = (w_c.scalar_type() == torch::kFloat32) ? gw : torch::empty({total_cols}, w_c.options().dtype(torch::kFloat32));
            hipLaunchKernelGGL(
                (reduce_partial_gw_kernel<float>),
                dim3(red_blocks), dim3(red_threads), 0, stream,
                partial_gw.data_ptr<float>(), gw_f.data_ptr<float>(), num_chunks, total_cols
            );
            if (w_c.scalar_type() != torch::kFloat32) gw = gw_f.to(w_c.scalar_type());
        }
    }
    return {gx, gw};
}

torch::Tensor hc_gate_mix_fwd(
    const torch::Tensor& x_normed,
    const torch::Tensor& gate_logits,
    int64_t hc_count,
    int64_t hidden_size
) {
    c10::DeviceGuard guard(x_normed.device());
    auto x_c = x_normed.is_contiguous() ? x_normed : x_normed.contiguous();
    auto g_c = gate_logits.is_contiguous() ? gate_logits : gate_logits.contiguous();
    int64_t num_rows = x_c.numel() / (hc_count * hidden_size);

    c10::DimVector out_shape(x_c.sizes().begin(), x_c.sizes().end());
    out_shape.back() = hidden_size;
    auto out = torch::empty(out_shape, x_c.options());

    auto stream = at::hip::getCurrentHIPStream();
    int threads = 256;

    if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 &&
        hc_count == 4 && (hidden_size & 3) == 0 && num_rows > 0 && num_rows <= 65535 &&
        is_8b_aligned(x_c.data_ptr()) && is_8b_aligned(g_c.data_ptr()) && is_8b_aligned(out.data_ptr())) {
        int64_t num_vec4 = hidden_size >> 2;
        int fwd_threads = 128;
        int bx = static_cast<int>((num_vec4 + fwd_threads - 1) / fwd_threads);
        dim3 grid(static_cast<unsigned int>(bx), static_cast<unsigned int>(num_rows));
        hipLaunchKernelGGL(
            hc_gate_mix_fwd_bf16_vec4_hc4_kernel,
            grid, dim3(fwd_threads), 0, stream,
            x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
            num_vec4
        );
    } else if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 &&
        (hidden_size & 7) == 0 && is_16b_aligned(x_c.data_ptr()) && is_16b_aligned(g_c.data_ptr()) && is_16b_aligned(out.data_ptr())) {
        int64_t total_vecs = num_rows * (hidden_size >> 3);
        int blocks = static_cast<int>((total_vecs + threads - 1) / threads);
        hipLaunchKernelGGL(
            hc_gate_mix_fwd_bf16_vec8_kernel,
            dim3(blocks), dim3(threads), 0, stream,
            x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
            num_rows, hc_count, hidden_size
        );
    } else if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16) {
        int64_t total = num_rows * hidden_size;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(
            (hc_gate_mix_fwd_generic_kernel<at::BFloat16>),
            dim3(blocks), dim3(threads), 0, stream,
            x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(), out.data_ptr<at::BFloat16>(),
            num_rows, hc_count, hidden_size
        );
    } else {
        auto x_f = x_c.to(torch::kFloat32);
        auto g_f = g_c.to(torch::kFloat32);
        auto out_f = torch::empty(out_shape, x_f.options());
        int64_t total = num_rows * hidden_size;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(
            (hc_gate_mix_fwd_generic_kernel<float>),
            dim3(blocks), dim3(threads), 0, stream,
            x_f.data_ptr<float>(), g_f.data_ptr<float>(), out_f.data_ptr<float>(),
            num_rows, hc_count, hidden_size
        );
        out = out_f.to(x_c.scalar_type());
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> hc_gate_mix_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& x_normed,
    const torch::Tensor& gate_logits,
    int64_t hc_count,
    int64_t hidden_size
) {
    c10::DeviceGuard guard(x_normed.device());
    auto go_c = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();
    auto x_c = x_normed.is_contiguous() ? x_normed : x_normed.contiguous();
    auto g_c = gate_logits.is_contiguous() ? gate_logits : gate_logits.contiguous();
    int64_t num_rows = x_c.numel() / (hc_count * hidden_size);

    auto gx = torch::empty_like(x_c);
    auto gg = torch::empty_like(g_c);
    auto stream = at::hip::getCurrentHIPStream();
    int threads = 256;

    int64_t num_vec8 = hidden_size >> 3;
    float inv_hc = 1.0f / static_cast<float>(hc_count);
    if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 &&
        go_c.scalar_type() == torch::kBFloat16 && (hidden_size & 7) == 0 &&
        hc_count > 0 && hc_count <= 16 && num_rows > 0 && num_rows <= 65535 &&
        is_16b_aligned(go_c.data_ptr()) && is_16b_aligned(x_c.data_ptr()) && is_16b_aligned(g_c.data_ptr()) &&
        is_16b_aligned(gx.data_ptr()) && is_16b_aligned(gg.data_ptr())) {
        int bx = static_cast<int>((num_vec8 + kWaveSize - 1) / kWaveSize);
        dim3 grid(static_cast<unsigned int>(bx), static_cast<unsigned int>(num_rows));
        dim3 blk(kWaveSize, static_cast<unsigned int>(hc_count));
        if (hc_count <= 4) {
            hipLaunchKernelGGL(
                (hc_gate_mix_bwd_bf16_lds_kernel<uint4, 4, 256>),
                grid, blk, 0, stream,
                go_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
                gx.data_ptr<at::BFloat16>(), gg.data_ptr<at::BFloat16>(),
                num_vec8, hc_count, inv_hc
            );
        } else {
            hipLaunchKernelGGL(
                (hc_gate_mix_bwd_bf16_lds_kernel<uint4, 4, 1024>),
                grid, blk, 0, stream,
                go_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
                gx.data_ptr<at::BFloat16>(), gg.data_ptr<at::BFloat16>(),
                num_vec8, hc_count, inv_hc
            );
        }
    } else if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 &&
        go_c.scalar_type() == torch::kBFloat16 && (hidden_size & 3) == 0 &&
        hc_count > 0 && hc_count <= 16 && num_rows > 0 && num_rows <= 65535 &&
        is_8b_aligned(go_c.data_ptr()) && is_8b_aligned(x_c.data_ptr()) && is_8b_aligned(g_c.data_ptr()) &&
        is_8b_aligned(gx.data_ptr()) && is_8b_aligned(gg.data_ptr())) {
        int64_t num_vec4 = hidden_size >> 2;
        int bx = static_cast<int>((num_vec4 + kWaveSize - 1) / kWaveSize);
        dim3 grid(static_cast<unsigned int>(bx), static_cast<unsigned int>(num_rows));
        dim3 blk(kWaveSize, static_cast<unsigned int>(hc_count));
        if (hc_count <= 4) {
            hipLaunchKernelGGL(
                (hc_gate_mix_bwd_bf16_lds_kernel<uint2, 2, 256>),
                grid, blk, 0, stream,
                go_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
                gx.data_ptr<at::BFloat16>(), gg.data_ptr<at::BFloat16>(),
                num_vec4, hc_count, inv_hc
            );
        } else {
            hipLaunchKernelGGL(
                (hc_gate_mix_bwd_bf16_lds_kernel<uint2, 2, 1024>),
                grid, blk, 0, stream,
                go_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
                gx.data_ptr<at::BFloat16>(), gg.data_ptr<at::BFloat16>(),
                num_vec4, hc_count, inv_hc
            );
        }
    } else if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 &&
        go_c.scalar_type() == torch::kBFloat16 && (hidden_size & 7) == 0 &&
        is_16b_aligned(go_c.data_ptr()) && is_16b_aligned(x_c.data_ptr()) && is_16b_aligned(g_c.data_ptr())) {
        int64_t total_vecs = num_rows * (hidden_size >> 3);
        int blocks = static_cast<int>((total_vecs + threads - 1) / threads);
        hipLaunchKernelGGL(
            hc_gate_mix_bwd_bf16_vec8_kernel,
            dim3(blocks), dim3(threads), 0, stream,
            go_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
            gx.data_ptr<at::BFloat16>(), gg.data_ptr<at::BFloat16>(),
            num_rows, hc_count, hidden_size
        );
    } else if (x_c.scalar_type() == torch::kBFloat16 && g_c.scalar_type() == torch::kBFloat16 && go_c.scalar_type() == torch::kBFloat16) {
        int64_t total = num_rows * hidden_size;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(
            (hc_gate_mix_bwd_generic_kernel<at::BFloat16>),
            dim3(blocks), dim3(threads), 0, stream,
            go_c.data_ptr<at::BFloat16>(), x_c.data_ptr<at::BFloat16>(), g_c.data_ptr<at::BFloat16>(),
            gx.data_ptr<at::BFloat16>(), gg.data_ptr<at::BFloat16>(),
            num_rows, hc_count, hidden_size
        );
    } else {
        auto go_f = go_c.to(torch::kFloat32);
        auto x_f = x_c.to(torch::kFloat32);
        auto g_f = g_c.to(torch::kFloat32);
        auto gx_f = torch::empty_like(x_f);
        auto gg_f = torch::empty_like(g_f);
        int64_t total = num_rows * hidden_size;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(
            (hc_gate_mix_bwd_generic_kernel<float>),
            dim3(blocks), dim3(threads), 0, stream,
            go_f.data_ptr<float>(), x_f.data_ptr<float>(), g_f.data_ptr<float>(),
            gx_f.data_ptr<float>(), gg_f.data_ptr<float>(),
            num_rows, hc_count, hidden_size
        );
        gx = gx_f.to(x_c.scalar_type());
        gg = gg_f.to(g_c.scalar_type());
    }
    return {gx, gg};
}

torch::Tensor hc_combine_fwd(
    const torch::Tensor& hyper_input,
    const torch::Tensor& block_output,
    const torch::Tensor& injection_weights
) {
    c10::DeviceGuard guard(hyper_input.device());
    auto h_c = hyper_input.contiguous();
    auto b_c = block_output.contiguous();
    auto w_c = injection_weights.contiguous();
    int64_t hc_count = w_c.size(-1);
    int64_t hidden_size = b_c.size(-1);
    int64_t num_rows = b_c.numel() / hidden_size;

    auto out = torch::empty_like(h_c);
    auto stream = at::hip::getCurrentHIPStream();
    int threads = 256;

    if (h_c.scalar_type() == torch::kBFloat16 && b_c.scalar_type() == torch::kBFloat16 &&
        w_c.scalar_type() == torch::kBFloat16 && (hidden_size & 7) == 0 &&
        is_16b_aligned(h_c.data_ptr()) && is_16b_aligned(b_c.data_ptr()) && is_16b_aligned(out.data_ptr())) {
        int64_t total_vecs = num_rows * (hidden_size >> 3);
        int blocks = static_cast<int>((total_vecs + threads - 1) / threads);
        hipLaunchKernelGGL(
            hc_combine_fwd_bf16_vec8_kernel,
            dim3(blocks), dim3(threads), 0, stream,
            h_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(), num_rows, hc_count, hidden_size
        );
    } else if (h_c.scalar_type() == torch::kBFloat16 && b_c.scalar_type() == torch::kBFloat16 && w_c.scalar_type() == torch::kBFloat16) {
        int64_t total = num_rows * hidden_size;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(
            (hc_combine_fwd_generic_kernel<at::BFloat16>),
            dim3(blocks), dim3(threads), 0, stream,
            h_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(), num_rows, hc_count, hidden_size
        );
    } else {
        auto h_f = h_c.to(torch::kFloat32);
        auto b_f = b_c.to(torch::kFloat32);
        auto w_f = w_c.to(torch::kFloat32);
        auto out_f = torch::empty_like(h_f);
        int64_t total = num_rows * hidden_size;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        hipLaunchKernelGGL(
            (hc_combine_fwd_generic_kernel<float>),
            dim3(blocks), dim3(threads), 0, stream,
            h_f.data_ptr<float>(), b_f.data_ptr<float>(), w_f.data_ptr<float>(),
            out_f.data_ptr<float>(), num_rows, hc_count, hidden_size
        );
        out = out_f.to(h_c.scalar_type());
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> hc_combine_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& block_output,
    const torch::Tensor& injection_weights
) {
    c10::DeviceGuard guard(grad_out.device());
    auto g_c = grad_out.contiguous();
    auto b_c = block_output.contiguous();
    auto w_c = injection_weights.contiguous();
    int64_t hc_count = w_c.size(-1);
    int64_t hidden_size = b_c.size(-1);
    int64_t num_rows = b_c.numel() / hidden_size;

    auto grad_block = torch::empty_like(b_c);
    auto grad_inj = torch::empty_like(w_c);
    auto stream = at::hip::getCurrentHIPStream();

    if (g_c.scalar_type() == torch::kBFloat16 && b_c.scalar_type() == torch::kBFloat16 &&
        w_c.scalar_type() == torch::kBFloat16 && hidden_size == 2048 &&
        is_16b_aligned(g_c.data_ptr()) && is_16b_aligned(b_c.data_ptr()) && is_16b_aligned(grad_block.data_ptr())) {
        hipLaunchKernelGGL(
            hc_combine_bwd_bf16_2048_kernel,
            dim3(static_cast<unsigned int>(num_rows)), dim3(256), 0, stream,
            g_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
            grad_block.data_ptr<at::BFloat16>(), grad_inj.data_ptr<at::BFloat16>(),
            num_rows, hc_count
        );
    } else if (g_c.scalar_type() == torch::kBFloat16 && b_c.scalar_type() == torch::kBFloat16 && w_c.scalar_type() == torch::kBFloat16) {
        hipLaunchKernelGGL(
            (hc_combine_bwd_generic_kernel<at::BFloat16>),
            dim3(static_cast<unsigned int>(num_rows)), dim3(256), 0, stream,
            g_c.data_ptr<at::BFloat16>(), b_c.data_ptr<at::BFloat16>(), w_c.data_ptr<at::BFloat16>(),
            grad_block.data_ptr<at::BFloat16>(), grad_inj.data_ptr<at::BFloat16>(),
            num_rows, hc_count, hidden_size
        );
    } else {
        auto g_f = g_c.to(torch::kFloat32);
        auto b_f = b_c.to(torch::kFloat32);
        auto w_f = w_c.to(torch::kFloat32);
        auto gb_f = torch::empty_like(b_f);
        auto gi_f = torch::empty_like(w_f);
        hipLaunchKernelGGL(
            (hc_combine_bwd_generic_kernel<float>),
            dim3(static_cast<unsigned int>(num_rows)), dim3(256), 0, stream,
            g_f.data_ptr<float>(), b_f.data_ptr<float>(), w_f.data_ptr<float>(),
            gb_f.data_ptr<float>(), gi_f.data_ptr<float>(),
            num_rows, hc_count, hidden_size
        );
        grad_block = gb_f.to(b_c.scalar_type());
        grad_inj = gi_f.to(w_c.scalar_type());
    }
    return {grad_block, grad_inj};
}

}  // namespace qwen4_hip
