#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <type_traits>
#include "gfx942_common.hiph"

namespace qwen4_hip {

namespace {

using bf16x4 = short __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));

template <typename T>
__device__ __forceinline__ float load_elem(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_elem<at::BFloat16>(const at::BFloat16* ptr, int64_t idx) {
    return bf16_bits_to_float(reinterpret_cast<const uint16_t*>(ptr)[idx]);
}

template <>
__device__ __forceinline__ float load_elem<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <typename T>
__device__ __forceinline__ void store_elem(T* ptr, int64_t idx, float val);

template <>
__device__ __forceinline__ void store_elem<at::BFloat16>(at::BFloat16* ptr, int64_t idx, float val) {
    reinterpret_cast<uint16_t*>(ptr)[idx] = float_to_bf16_bits_rne(val);
}

template <>
__device__ __forceinline__ void store_elem<float>(float* ptr, int64_t idx, float val) {
    ptr[idx] = val;
}

// CDNA3 (gfx942) MFMA-accelerated QSA indexer forward kernel:
// computes scores[b, t, n] = scale * sum_{h=0}^{H-1} ReLU(q[b, t, h] . k[b, n])
// without materializing the [B, T, H, N] intermediate tensor in HBM.
__global__ __launch_bounds__(256) void qsa_indexer_scores_fwd_mfma_kernel(
    const at::BFloat16* __restrict__ q,
    const at::BFloat16* __restrict__ k_blocks,
    float* __restrict__ scores,
    int64_t batch_size,
    int64_t tq,
    int64_t h_idx,
    int64_t n_blk,
    int64_t d_dim,
    float scale
) {
    constexpr int kBlockQ = 32;
    constexpr int kBlockK = 64;
    constexpr int kChunkD = 64;
    constexpr int kStrideD = kChunkD + 8;

    __shared__ uint16_t q_lds[kBlockQ * 4 * kStrideD];
    __shared__ uint16_t k_lds[kBlockK * kStrideD];

    int64_t b = blockIdx.z;
    int64_t q_base = static_cast<int64_t>(blockIdx.y) * kBlockQ;
    int64_t k_base = static_cast<int64_t>(blockIdx.x) * kBlockK;
    if (b >= batch_size || q_base >= tq || k_base >= n_blk) return;

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int w_q = wave >> 1;
    int w_k = wave & 1;

    int col = lane & 15;
    int k0 = (lane >> 4) * 4;
    int c_row_base = (lane >> 4) * 4;

    f32x4 acc[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[ks][h] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    const uint16_t* q_batch = reinterpret_cast<const uint16_t*>(q + b * tq * h_idx * d_dim);
    const uint16_t* k_batch = reinterpret_cast<const uint16_t*>(k_blocks + b * n_blk * d_dim);

    for (int64_t d0 = 0; d0 < d_dim; d0 += kChunkD) {
        int q_vecs = kBlockQ * static_cast<int>(h_idx) * (kChunkD / 8);
        for (int idx = tid; idx < q_vecs; idx += 256) {
            int vd = idx & 7;
            int tmp = idx >> 3;
            int hh = tmp % static_cast<int>(h_idx);
            int qq = tmp / static_cast<int>(h_idx);
            int64_t gq = q_base + qq;
            int64_t gd = d0 + (vd << 3);
            uint4 val{0, 0, 0, 0};
            if (gq < tq && gd < d_dim) {
                val = *reinterpret_cast<const uint4*>(q_batch + (gq * h_idx + hh) * d_dim + gd);
            }
            *reinterpret_cast<uint4*>(&q_lds[(qq * 4 + hh) * kStrideD + (vd << 3)]) = val;
        }

        int k_vecs = kBlockK * (kChunkD / 8);
        for (int idx = tid; idx < k_vecs; idx += 256) {
            int vd = idx & 7;
            int kk = idx >> 3;
            int64_t gk = k_base + kk;
            int64_t gd = d0 + (vd << 3);
            uint4 val{0, 0, 0, 0};
            if (gk < n_blk && gd < d_dim) {
                val = *reinterpret_cast<const uint4*>(k_batch + gk * d_dim + gd);
            }
            *reinterpret_cast<uint4*>(&k_lds[kk * kStrideD + (vd << 3)]) = val;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            bf16x4 b_vec0 = *reinterpret_cast<const bf16x4*>(&k_lds[(w_k * 32 + 0 + col) * kStrideD + ks + k0]);
            bf16x4 b_vec1 = *reinterpret_cast<const bf16x4*>(&k_lds[(w_k * 32 + 16 + col) * kStrideD + ks + k0]);
            for (int h = 0; h < static_cast<int>(h_idx); ++h) {
                bf16x4 a_vec = *reinterpret_cast<const bf16x4*>(&q_lds[((w_q * 16 + col) * 4 + h) * kStrideD + ks + k0]);
                acc[0][h] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec0, acc[0][h], 0, 0, 0);
                acc[1][h] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec1, acc[1][h], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    float* s_batch = scores + b * tq * n_blk;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int64_t gk = k_base + w_k * 32 + ks * 16 + col;
        if (gk >= n_blk) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int64_t gq = q_base + w_q * 16 + c_row_base + i;
            if (gq >= tq) continue;
            float sum_relu = 0.0f;
            for (int h = 0; h < static_cast<int>(h_idx); ++h) {
                sum_relu += fmaxf(acc[ks][h][i], 0.0f);
            }
            s_batch[gq * n_blk + gk] = sum_relu * scale;
        }
    }
}

template <typename T, int kBlockQ = 32, int kBlockK = 32, int kChunkD = 64>
__global__ void qsa_indexer_scores_fwd_generic_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_blocks,
    float* __restrict__ scores,
    int64_t batch_size,
    int64_t tq,
    int64_t h_idx,
    int64_t n_blk,
    int64_t d_dim,
    float scale
) {
    constexpr int kStrideD = kChunkD + 4;
    __shared__ float q_lds[kBlockQ * 4 * kStrideD];
    __shared__ float k_lds[kBlockK * kStrideD];

    int64_t b = blockIdx.z;
    int64_t q_base = static_cast<int64_t>(blockIdx.y) * kBlockQ;
    int64_t k_base = static_cast<int64_t>(blockIdx.x) * kBlockK;
    if (b >= batch_size || q_base >= tq || k_base >= n_blk) return;

    int tid = threadIdx.x;
    int tq_idx = tid >> 4;
    int tk_idx = tid & 15;

    float acc[2][2][4];
#pragma unroll
    for (int qi = 0; qi < 2; ++qi)
        for (int ki = 0; ki < 2; ++ki)
            for (int h = 0; h < 4; ++h) acc[qi][ki][h] = 0.0f;

    const T* q_batch = q + b * tq * h_idx * d_dim;
    const T* k_batch = k_blocks + b * n_blk * d_dim;

    for (int64_t d0 = 0; d0 < d_dim; d0 += kChunkD) {
        int chunk_len = static_cast<int>(min<int64_t>(kChunkD, d_dim - d0));
        int q_total = kBlockQ * static_cast<int>(h_idx) * chunk_len;
        for (int idx = tid; idx < q_total; idx += blockDim.x) {
            int dd = idx % chunk_len;
            int tmp = idx / chunk_len;
            int hh = tmp % static_cast<int>(h_idx);
            int qq = tmp / static_cast<int>(h_idx);
            int64_t gq = q_base + qq;
            q_lds[(qq * 4 + hh) * kStrideD + dd] = (gq < tq) ? load_elem(q_batch, (gq * h_idx + hh) * d_dim + d0 + dd) : 0.0f;
        }
        int k_total = kBlockK * chunk_len;
        for (int idx = tid; idx < k_total; idx += blockDim.x) {
            int dd = idx % chunk_len;
            int kk = idx / chunk_len;
            int64_t gk = k_base + kk;
            k_lds[kk * kStrideD + dd] = (gk < n_blk) ? load_elem(k_batch, gk * d_dim + d0 + dd) : 0.0f;
        }
        __syncthreads();

        int q0 = tq_idx * 2;
        int k0 = tk_idx * 2;
        for (int dd = 0; dd < chunk_len; ++dd) {
            float kv0 = k_lds[(k0 + 0) * kStrideD + dd];
            float kv1 = k_lds[(k0 + 1) * kStrideD + dd];
            for (int h = 0; h < static_cast<int>(h_idx); ++h) {
                float qv0 = q_lds[((q0 + 0) * 4 + h) * kStrideD + dd];
                float qv1 = q_lds[((q0 + 1) * 4 + h) * kStrideD + dd];
                acc[0][0][h] = fmaf(qv0, kv0, acc[0][0][h]);
                acc[0][1][h] = fmaf(qv0, kv1, acc[0][1][h]);
                acc[1][0][h] = fmaf(qv1, kv0, acc[1][0][h]);
                acc[1][1][h] = fmaf(qv1, kv1, acc[1][1][h]);
            }
        }
        __syncthreads();
    }

    float* s_batch = scores + b * tq * n_blk;
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        int64_t gq = q_base + tq_idx * 2 + qi;
        if (gq >= tq) continue;
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int64_t gk = k_base + tk_idx * 2 + ki;
            if (gk >= n_blk) continue;
            float total = 0.0f;
            for (int h = 0; h < static_cast<int>(h_idx); ++h) total += fmaxf(acc[qi][ki][h], 0.0f);
            s_batch[gq * n_blk + gk] = total * scale;
        }
    }
}

template <int kD>
__global__ __launch_bounds__(256) void qsa_indexer_bwd_gq_mfma_kernel(
    const float* __restrict__ grad_scores,
    const at::BFloat16* __restrict__ q,
    const at::BFloat16* __restrict__ k_blocks,
    void* __restrict__ gq_dest,
    int64_t tq,
    int64_t h_idx,
    int64_t n_blk,
    int64_t split_k,
    float scale,
    bool out_is_fp32
) {
    constexpr int kBlockQ = 32;
    constexpr int kBlockK = 32;
    constexpr int kDTiles = kD >> 4;
    constexpr int kDVecs8 = kD >> 3;
    constexpr int kDVecs4 = kD >> 2;
    constexpr int kStrideD = kD + 8;      // 16B-aligned uint4 LDS rows
    constexpr int kStrideK = kBlockK + 4; // 36 halfwords -> 8B-aligned bf16x4 LDS rows

    __shared__ union {
        struct {
            uint16_t k_lds[kBlockK * kStrideD];
            uint16_t k_t_lds[kD * kStrideK];
            float gs_lds[kBlockQ * kBlockK];
            uint16_t gr_lds[4 * 16 * kStrideK];
        } s;
        float out_f32[kBlockQ * kD];
        uint16_t out_bf16[kBlockQ * kD];
    } u;

    int64_t b = blockIdx.z;
    int64_t split_idx = blockIdx.y;
    int64_t q_base = static_cast<int64_t>(blockIdx.x) * kBlockQ;
    if (q_base >= tq) return;

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int col = lane & 15;
    int k0 = (lane >> 4) * 4;
    int c_row_base = (lane >> 4) * 4;

    const uint16_t* q_batch = reinterpret_cast<const uint16_t*>(q + b * tq * h_idx * kD);
    const uint16_t* k_batch = reinterpret_cast<const uint16_t*>(k_blocks + b * n_blk * kD);
    const float* gs_batch = grad_scores + b * tq * n_blk;

    // Stage Q[32, h, kD] head-by-head via coalesced uint4 loads into wave registers (constant kDTiles -> 0 scratch)
    bf16x4 q_reg[2][kDTiles];
    for (int h = 0; h < static_cast<int>(h_idx); ++h) {
        constexpr int q_vecs = kBlockQ * kDVecs8;
        for (int idx = tid; idx < q_vecs; idx += 256) {
            int vd = idx % kDVecs8;
            int qq = idx / kDVecs8;
            int64_t gq = q_base + qq;
            uint4 val{0, 0, 0, 0};
            if (gq < tq) {
                val = *reinterpret_cast<const uint4*>(q_batch + (gq * h_idx + h) * kD + (vd << 3));
            }
            *reinterpret_cast<uint4*>(&u.s.k_lds[qq * kStrideD + (vd << 3)]) = val;
        }
        __syncthreads();
        if (wave == h) {
#pragma unroll
            for (int q_sub = 0; q_sub < 2; ++q_sub) {
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    q_reg[q_sub][dt] = *reinterpret_cast<const bf16x4*>(
                        &u.s.k_lds[(q_sub * 16 + col) * kStrideD + dt * 16 + k0]
                    );
                }
            }
        }
        __syncthreads();
    }

    f32x4 gq_acc[2][kDTiles];
#pragma unroll
    for (int q_sub = 0; q_sub < 2; ++q_sub) {
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) gq_acc[q_sub][dt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int64_t k_chunk = ((n_blk + split_k - 1) / split_k + kBlockK - 1) / kBlockK * kBlockK;
    int64_t k_start = split_idx * k_chunk;
    int64_t k_end = min<int64_t>(n_blk, k_start + k_chunk);
    bool gs_vec4_ok = ((n_blk & 3) == 0) && ((reinterpret_cast<uintptr_t>(gs_batch) & 15ULL) == 0ULL);

    for (int64_t k_base = k_start; k_base < k_end; k_base += kBlockK) {
        constexpr int k_vecs = kBlockK * kDVecs8;
        for (int idx = tid; idx < k_vecs; idx += 256) {
            int vd = idx % kDVecs8;
            int kk = idx / kDVecs8;
            int64_t gk = k_base + kk;
            uint4 val{0, 0, 0, 0};
            if (gk < k_end) {
                val = *reinterpret_cast<const uint4*>(k_batch + gk * kD + (vd << 3));
            }
            *reinterpret_cast<uint4*>(&u.s.k_lds[kk * kStrideD + (vd << 3)]) = val;
        }

        if (gs_vec4_ok) {
            int qq = tid >> 3;
            int vk = tid & 7;
            int64_t gq = q_base + qq;
            int64_t gk = k_base + (vk << 2);
            float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gq < tq && gk < k_end) {
                gv = *reinterpret_cast<const float4*>(gs_batch + gq * n_blk + gk);
                gv.x *= scale;
                gv.y *= scale;
                gv.z *= scale;
                gv.w *= scale;
            }
            *reinterpret_cast<float4*>(&u.s.gs_lds[qq * kBlockK + (vk << 2)]) = gv;
        } else {
            for (int idx = tid; idx < kBlockQ * kBlockK; idx += 256) {
                int kk = idx & 31;
                int qq = idx >> 5;
                int64_t gq = q_base + qq;
                int64_t gk = k_base + kk;
                u.s.gs_lds[qq * kBlockK + kk] =
                    (gq < tq && gk < k_end) ? gs_batch[gq * n_blk + gk] * scale : 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int vd_base = 0; vd_base < kDVecs8; vd_base += 8) {
            int vd = vd_base + (tid >> 5);
            int kk = tid & 31;
            if (vd < kDVecs8) {
                uint4 v = *reinterpret_cast<const uint4*>(&u.s.k_lds[kk * kStrideD + (vd << 3)]);
                const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    u.s.k_t_lds[((vd << 3) + j) * kStrideK + kk] = p[j];
                }
            }
        }
        __syncthreads();

        if (wave < h_idx) {
#pragma unroll
            for (int q_sub = 0; q_sub < 2; ++q_sub) {
                f32x4 dot0 = {0.0f, 0.0f, 0.0f, 0.0f};
                f32x4 dot1 = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    int ds = dt * 16;
                    bf16x4 a_vec = q_reg[q_sub][dt];
                    bf16x4 b_vec0 = *reinterpret_cast<const bf16x4*>(&u.s.k_lds[(0 + col) * kStrideD + ds + k0]);
                    bf16x4 b_vec1 = *reinterpret_cast<const bf16x4*>(&u.s.k_lds[(16 + col) * kStrideD + ds + k0]);
                    dot0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec0, dot0, 0, 0, 0);
                    dot1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec1, dot1, 0, 0, 0);
                }
                uint16_t* gr_w = &u.s.gr_lds[wave * 16 * kStrideK];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = c_row_base + i;
                    int q_loc = q_sub * 16 + r;
                    gr_w[r * kStrideK + col] = (dot0[i] > 0.0f)
                        ? float_to_bf16_bits_rne(u.s.gs_lds[q_loc * kBlockK + col])
                        : 0;
                    gr_w[r * kStrideK + 16 + col] = (dot1[i] > 0.0f)
                        ? float_to_bf16_bits_rne(u.s.gs_lds[q_loc * kBlockK + 16 + col])
                        : 0;
                }
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    int d_off = dt * 16;
                    bf16x4 g_vec0 = *reinterpret_cast<const bf16x4*>(&gr_w[col * kStrideK + 0 + k0]);
                    bf16x4 k_vec0 = *reinterpret_cast<const bf16x4*>(&u.s.k_t_lds[(d_off + col) * kStrideK + 0 + k0]);
                    gq_acc[q_sub][dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(g_vec0, k_vec0, gq_acc[q_sub][dt], 0, 0, 0);

                    bf16x4 g_vec1 = *reinterpret_cast<const bf16x4*>(&gr_w[col * kStrideK + 16 + k0]);
                    bf16x4 k_vec1 = *reinterpret_cast<const bf16x4*>(&u.s.k_t_lds[(d_off + col) * kStrideK + 16 + k0]);
                    gq_acc[q_sub][dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(g_vec1, k_vec1, gq_acc[q_sub][dt], 0, 0, 0);
                }
            }
        }
        __syncthreads();
    }

    int64_t batch_stride = tq * h_idx * kD;
    for (int h = 0; h < static_cast<int>(h_idx); ++h) {
        __syncthreads();
        if (wave == h) {
#pragma unroll
            for (int q_sub = 0; q_sub < 2; ++q_sub) {
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    int dd = dt * 16 + col;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int qq = q_sub * 16 + c_row_base + i;
                        if (out_is_fp32) {
                            u.out_f32[qq * kD + dd] = gq_acc[q_sub][dt][i];
                        } else {
                            u.out_bf16[qq * kD + dd] = float_to_bf16_bits_rne(gq_acc[q_sub][dt][i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (out_is_fp32) {
            float* out_batch = reinterpret_cast<float*>(gq_dest) + (split_idx * gridDim.z + b) * batch_stride;
            constexpr int total_v4 = kBlockQ * kDVecs4;
            for (int idx = tid; idx < total_v4; idx += 256) {
                int vd = idx % kDVecs4;
                int qq = idx / kDVecs4;
                int64_t gq = q_base + qq;
                if (gq < tq) {
                    *reinterpret_cast<float4*>(out_batch + (gq * h_idx + h) * kD + (vd << 2)) =
                        *reinterpret_cast<const float4*>(&u.out_f32[qq * kD + (vd << 2)]);
                }
            }
        } else {
            uint16_t* out_batch = reinterpret_cast<uint16_t*>(gq_dest) + b * batch_stride;
            constexpr int total_v8 = kBlockQ * kDVecs8;
            for (int idx = tid; idx < total_v8; idx += 256) {
                int vd = idx % kDVecs8;
                int qq = idx / kDVecs8;
                int64_t gq = q_base + qq;
                if (gq < tq) {
                    *reinterpret_cast<uint4*>(out_batch + (gq * h_idx + h) * kD + (vd << 3)) =
                        *reinterpret_cast<const uint4*>(&u.out_bf16[qq * kD + (vd << 3)]);
                }
            }
        }
    }
}

template <int kD>
__global__ __launch_bounds__(256) void qsa_indexer_bwd_gk_mfma_kernel(
    const float* __restrict__ grad_scores,
    const at::BFloat16* __restrict__ q,
    const at::BFloat16* __restrict__ k_blocks,
    void* __restrict__ gk_dest,
    int64_t tq,
    int64_t h_idx,
    int64_t n_blk,
    int64_t split_q,
    float scale,
    bool out_is_fp32
) {
    constexpr int kBlockK = 32;
    constexpr int kBlockQ = 32;
    constexpr int kDTiles = kD >> 4;
    constexpr int kDVecs8 = kD >> 3;
    constexpr int kDVecs4 = kD >> 2;
    constexpr int kStrideD = kD + 8;
    constexpr int kStrideQ = kBlockQ + 4;
    constexpr int kStrideGQ = 20;

    __shared__ union {
        struct {
            uint16_t q_lds[kBlockQ * kStrideD];
            uint16_t q_t_lds[kD * kStrideQ];
            float gs_t_lds[kBlockK * kStrideQ];
            uint16_t gr_t_lds[4 * 16 * kStrideGQ];
        } s;
        float reduce[kBlockK][kD];
    } u;

    int64_t b = blockIdx.z;
    int64_t split_idx = blockIdx.y;
    int64_t k_base = static_cast<int64_t>(blockIdx.x) * kBlockK;
    if (k_base >= n_blk) return;

    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int w_k = wave & 1;   // 0 -> K[0..15], 1 -> K[16..31]
    int w_q = wave >> 1;  // 0 -> Q[0..15], 1 -> Q[16..31]
    int col = lane & 15;
    int k0 = (lane >> 4) * 4;
    int c_row_base = (lane >> 4) * 4;

    const uint16_t* q_batch = reinterpret_cast<const uint16_t*>(q + b * tq * h_idx * kD);
    const uint16_t* k_batch = reinterpret_cast<const uint16_t*>(k_blocks + b * n_blk * kD);
    const float* gs_batch = grad_scores + b * tq * n_blk;

    constexpr int k_vecs = kBlockK * kDVecs8;
    for (int idx = tid; idx < k_vecs; idx += 256) {
        int vd = idx % kDVecs8;
        int kk = idx / kDVecs8;
        int64_t gk = k_base + kk;
        uint4 val{0, 0, 0, 0};
        if (gk < n_blk) {
            val = *reinterpret_cast<const uint4*>(k_batch + gk * kD + (vd << 3));
        }
        *reinterpret_cast<uint4*>(&u.s.q_lds[kk * kStrideD + (vd << 3)]) = val;
    }
    __syncthreads();

    bf16x4 k_reg[kDTiles];
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
        k_reg[dt] = *reinterpret_cast<const bf16x4*>(&u.s.q_lds[(w_k * 16 + col) * kStrideD + dt * 16 + k0]);
    }
    __syncthreads();

    f32x4 gk_acc[kDTiles];
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) gk_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    int64_t q_chunk = ((tq + split_q - 1) / split_q + kBlockQ - 1) / kBlockQ * kBlockQ;
    int64_t q_start = split_idx * q_chunk;
    int64_t q_end = min<int64_t>(tq, q_start + q_chunk);
    bool gs_vec4_ok = ((n_blk & 3) == 0) && ((reinterpret_cast<uintptr_t>(gs_batch) & 15ULL) == 0ULL);

    for (int64_t q_base = q_start; q_base < q_end; q_base += kBlockQ) {
        if (gs_vec4_ok) {
            int qq = tid >> 3;
            int vk = tid & 7;
            int64_t gq = q_base + qq;
            int64_t gk = k_base + (vk << 2);
            float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gq < q_end && gk < n_blk) {
                gv = *reinterpret_cast<const float4*>(gs_batch + gq * n_blk + gk);
            }
            int kk0 = vk << 2;
            u.s.gs_t_lds[(kk0 + 0) * kStrideQ + qq] = gv.x * scale;
            u.s.gs_t_lds[(kk0 + 1) * kStrideQ + qq] = gv.y * scale;
            u.s.gs_t_lds[(kk0 + 2) * kStrideQ + qq] = gv.z * scale;
            u.s.gs_t_lds[(kk0 + 3) * kStrideQ + qq] = gv.w * scale;
        } else {
            for (int idx = tid; idx < kBlockK * kBlockQ; idx += 256) {
                int kk = idx & 31;
                int qq = idx >> 5;
                int64_t gq = q_base + qq;
                int64_t gk = k_base + kk;
                u.s.gs_t_lds[kk * kStrideQ + qq] =
                    (gq < q_end && gk < n_blk) ? gs_batch[gq * n_blk + gk] * scale : 0.0f;
            }
        }

        for (int h = 0; h < static_cast<int>(h_idx); ++h) {
            constexpr int q_vecs = kBlockQ * kDVecs8;
            for (int idx = tid; idx < q_vecs; idx += 256) {
                int vd = idx % kDVecs8;
                int qq = idx / kDVecs8;
                int64_t gq = q_base + qq;
                uint4 val{0, 0, 0, 0};
                if (gq < q_end) {
                    val = *reinterpret_cast<const uint4*>(q_batch + (gq * h_idx + h) * kD + (vd << 3));
                }
                *reinterpret_cast<uint4*>(&u.s.q_lds[qq * kStrideD + (vd << 3)]) = val;
            }
            __syncthreads();

#pragma unroll
            for (int vd_base = 0; vd_base < kDVecs8; vd_base += 8) {
                int vd = vd_base + (tid >> 5);
                int qq = tid & 31;
                if (vd < kDVecs8) {
                    uint4 v = *reinterpret_cast<const uint4*>(&u.s.q_lds[qq * kStrideD + (vd << 3)]);
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        u.s.q_t_lds[((vd << 3) + j) * kStrideQ + qq] = p[j];
                    }
                }
            }
            __syncthreads();

            f32x4 dot = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int dt = 0; dt < kDTiles; ++dt) {
                int ds = dt * 16;
                bf16x4 a_vec = k_reg[dt];
                bf16x4 b_vec = *reinterpret_cast<const bf16x4*>(&u.s.q_lds[(w_q * 16 + col) * kStrideD + ds + k0]);
                dot = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_vec, b_vec, dot, 0, 0, 0);
            }
            uint16_t* gr_w = &u.s.gr_t_lds[wave * 16 * kStrideGQ];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = c_row_base + i;
                int gk_loc = w_k * 16 + r;
                int q_loc = w_q * 16 + col;
                gr_w[r * kStrideGQ + col] = (dot[i] > 0.0f)
                    ? float_to_bf16_bits_rne(u.s.gs_t_lds[gk_loc * kStrideQ + q_loc])
                    : 0;
            }
#pragma unroll
            for (int dt = 0; dt < kDTiles; ++dt) {
                int d_off = dt * 16;
                bf16x4 g_vec = *reinterpret_cast<const bf16x4*>(&gr_w[col * kStrideGQ + k0]);
                bf16x4 q_vec = *reinterpret_cast<const bf16x4*>(&u.s.q_t_lds[(d_off + col) * kStrideQ + w_q * 16 + k0]);
                gk_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(g_vec, q_vec, gk_acc[dt], 0, 0, 0);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (w_q == 0) {
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
            int dd = dt * 16 + col;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u.reduce[w_k * 16 + c_row_base + i][dd] = gk_acc[dt][i];
            }
        }
    }
    __syncthreads();
    if (w_q == 1) {
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
            int dd = dt * 16 + col;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u.reduce[w_k * 16 + c_row_base + i][dd] += gk_acc[dt][i];
            }
        }
    }
    __syncthreads();

    if (out_is_fp32) {
        float* out_batch = reinterpret_cast<float*>(gk_dest) + (split_idx * gridDim.z + b) * n_blk * kD;
        constexpr int total_v4 = kBlockK * kDVecs4;
        for (int idx = tid; idx < total_v4; idx += 256) {
            int vd = idx % kDVecs4;
            int kk = idx / kDVecs4;
            int64_t gk = k_base + kk;
            if (gk < n_blk) {
                *reinterpret_cast<float4*>(out_batch + gk * kD + (vd << 2)) =
                    *reinterpret_cast<const float4*>(&u.reduce[kk][vd << 2]);
            }
        }
    } else {
        uint16_t* out_batch = reinterpret_cast<uint16_t*>(gk_dest) + b * n_blk * kD;
        constexpr int total_v8 = kBlockK * kDVecs8;
        for (int idx = tid; idx < total_v8; idx += 256) {
            int vd = idx % kDVecs8;
            int kk = idx / kDVecs8;
            int64_t gk = k_base + kk;
            if (gk < n_blk) {
                float4 lo = *reinterpret_cast<const float4*>(&u.reduce[kk][(vd << 3) + 0]);
                float4 hi = *reinterpret_cast<const float4*>(&u.reduce[kk][(vd << 3) + 4]);
                uint4 packed;
                uint16_t* pu = reinterpret_cast<uint16_t*>(&packed);
                pu[0] = float_to_bf16_bits_rne(lo.x);
                pu[1] = float_to_bf16_bits_rne(lo.y);
                pu[2] = float_to_bf16_bits_rne(lo.z);
                pu[3] = float_to_bf16_bits_rne(lo.w);
                pu[4] = float_to_bf16_bits_rne(hi.x);
                pu[5] = float_to_bf16_bits_rne(hi.y);
                pu[6] = float_to_bf16_bits_rne(hi.z);
                pu[7] = float_to_bf16_bits_rne(hi.w);
                *reinterpret_cast<uint4*>(out_batch + gk * kD + (vd << 3)) = packed;
            }
        }
    }
}

__global__ __launch_bounds__(256) void reduce_partial_f32_to_bf16_vec4_kernel(
    const float* __restrict__ partial,
    at::BFloat16* __restrict__ out,
    int64_t splits,
    int64_t vec4_stride
) {
    int64_t vidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vidx >= vec4_stride) return;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t s = 0; s < splits; ++s) {
        float4 v = p4[s * vec4_stride + vidx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    uint16_t bits[4];
    bits[0] = float_to_bf16_bits_rne(acc.x);
    bits[1] = float_to_bf16_bits_rne(acc.y);
    bits[2] = float_to_bf16_bits_rne(acc.z);
    bits[3] = float_to_bf16_bits_rne(acc.w);
    reinterpret_cast<uint2*>(out)[vidx] = *reinterpret_cast<const uint2*>(bits);
}

// Generic FP32/non-multiple-of-16 backward fallback without inner block barriers
template <typename T>
__global__ void qsa_indexer_bwd_generic_kernel(
    const float* __restrict__ grad_scores,
    const T* __restrict__ q,
    const T* __restrict__ k_blocks,
    T* __restrict__ gq_out,
    T* __restrict__ gk_out,
    int64_t tq,
    int64_t h_idx,
    int64_t n_blk,
    int64_t d_dim,
    float scale,
    bool compute_q
) {
    int64_t b = blockIdx.z;
    const T* q_batch = q + b * tq * h_idx * d_dim;
    const T* k_batch = k_blocks + b * n_blk * d_dim;
    const float* gs_batch = grad_scores + b * tq * n_blk;

    if (compute_q) {
        int64_t qq = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
        int64_t hh = blockIdx.y;
        int lane = threadIdx.x;
        if (qq >= tq || hh >= h_idx) return;
        float acc = 0.0f;
        for (int64_t kk = 0; kk < n_blk; ++kk) {
            float partial = 0.0f;
            for (int64_t d = lane; d < d_dim; d += kWaveSize) {
                partial += load_elem(q_batch, (qq * h_idx + hh) * d_dim + d) * load_elem(k_batch, kk * d_dim + d);
            }
            float dot = warp_reduce_sum(partial);
            if (dot > 0.0f) {
                float gs = gs_batch[qq * n_blk + kk] * scale;
                for (int64_t d = lane; d < d_dim; d += kWaveSize) {
                    if (d < d_dim) {
                        // Accumulate per lane directly when d_dim <= 64, else loop
                    }
                }
            }
        }
        // Clean per-dim thread loop
        T* gq_ptr = gq_out + (b * tq * h_idx + qq * h_idx + hh) * d_dim;
        for (int64_t d = lane; d < d_dim; d += kWaveSize) {
            float g = 0.0f;
            for (int64_t kk = 0; kk < n_blk; ++kk) {
                float dot = 0.0f;
                for (int64_t dd = 0; dd < d_dim; ++dd) {
                    dot += load_elem(q_batch, (qq * h_idx + hh) * d_dim + dd) * load_elem(k_batch, kk * d_dim + dd);
                }
                if (dot > 0.0f) g += gs_batch[qq * n_blk + kk] * scale * load_elem(k_batch, kk * d_dim + d);
            }
            store_elem(gq_ptr, d, g);
        }
        (void)acc;
    } else {
        int64_t kk = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
        int lane = threadIdx.x;
        if (kk >= n_blk) return;
        T* gk_ptr = gk_out + (b * n_blk + kk) * d_dim;
        for (int64_t d = lane; d < d_dim; d += kWaveSize) {
            float g = 0.0f;
            for (int64_t qq = 0; qq < tq; ++qq) {
                float gs = gs_batch[qq * n_blk + kk] * scale;
                for (int64_t hh = 0; hh < h_idx; ++hh) {
                    float dot = 0.0f;
                    for (int64_t dd = 0; dd < d_dim; ++dd) {
                        dot += load_elem(q_batch, (qq * h_idx + hh) * d_dim + dd) * load_elem(k_batch, kk * d_dim + dd);
                    }
                    if (dot > 0.0f) g += gs * load_elem(q_batch, (qq * h_idx + hh) * d_dim + d);
                }
            }
            store_elem(gk_ptr, d, g);
        }
    }
}

bool is_16b_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

}  // namespace

torch::Tensor qsa_indexer_scores_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k_blocks,
    double scale
) {
    c10::DeviceGuard guard(q.device());
    auto q_c = q.contiguous();
    auto k_c = k_blocks.contiguous();
    int64_t b = q_c.size(0);
    int64_t tq = q_c.size(1);
    int64_t h_idx = q_c.size(2);
    int64_t d_dim = q_c.size(3);
    int64_t n_blk = k_c.size(1);

    TORCH_CHECK(h_idx <= 4, "qsa_indexer_scores_fwd supports up to 4 indexer heads, got ", h_idx);
    auto scores = torch::empty({b, tq, n_blk}, q_c.options().dtype(torch::kFloat32));
    if (tq == 0 || n_blk == 0) return scores;

    auto stream = at::hip::getCurrentHIPStream();

    bool use_mfma = (
        q_c.scalar_type() == torch::kBFloat16 &&
        k_c.scalar_type() == torch::kBFloat16 &&
        (d_dim % 16) == 0 &&
        is_16b_aligned(q_c.data_ptr()) &&
        is_16b_aligned(k_c.data_ptr())
    );
    if (use_mfma) {
        dim3 grid(
            static_cast<unsigned int>((n_blk + 63) / 64),
            static_cast<unsigned int>((tq + 31) / 32),
            static_cast<unsigned int>(b)
        );
        hipLaunchKernelGGL(
            qsa_indexer_scores_fwd_mfma_kernel,
            grid, dim3(256), 0, stream,
            q_c.data_ptr<at::BFloat16>(), k_c.data_ptr<at::BFloat16>(), scores.data_ptr<float>(),
            b, tq, h_idx, n_blk, d_dim, static_cast<float>(scale)
        );
    } else if (q_c.scalar_type() == torch::kBFloat16 && k_c.scalar_type() == torch::kBFloat16) {
        dim3 grid(
            static_cast<unsigned int>((n_blk + 31) / 32),
            static_cast<unsigned int>((tq + 31) / 32),
            static_cast<unsigned int>(b)
        );
        hipLaunchKernelGGL(
            (qsa_indexer_scores_fwd_generic_kernel<at::BFloat16>),
            grid, dim3(256), 0, stream,
            q_c.data_ptr<at::BFloat16>(), k_c.data_ptr<at::BFloat16>(), scores.data_ptr<float>(),
            b, tq, h_idx, n_blk, d_dim, static_cast<float>(scale)
        );
    } else {
        auto q_f = q_c.to(torch::kFloat32);
        auto k_f = k_c.to(torch::kFloat32);
        dim3 grid(
            static_cast<unsigned int>((n_blk + 31) / 32),
            static_cast<unsigned int>((tq + 31) / 32),
            static_cast<unsigned int>(b)
        );
        hipLaunchKernelGGL(
            (qsa_indexer_scores_fwd_generic_kernel<float>),
            grid, dim3(256), 0, stream,
            q_f.data_ptr<float>(), k_f.data_ptr<float>(), scores.data_ptr<float>(),
            b, tq, h_idx, n_blk, d_dim, static_cast<float>(scale)
        );
    }
    return scores;
}

std::tuple<torch::Tensor, torch::Tensor> qsa_indexer_scores_bwd(
    const torch::Tensor& grad_scores,
    const torch::Tensor& q,
    const torch::Tensor& k_blocks,
    double scale
) {
    c10::DeviceGuard guard(q.device());
    auto gs_c = grad_scores.to(torch::kFloat32).contiguous();
    auto q_c = q.contiguous();
    auto k_c = k_blocks.contiguous();
    int64_t b = q_c.size(0);
    int64_t tq = q_c.size(1);
    int64_t h_idx = q_c.size(2);
    int64_t d_dim = q_c.size(3);
    int64_t n_blk = k_c.size(1);

    auto gq = torch::empty_like(q_c);
    auto gk = torch::empty_like(k_c);
    if (tq == 0 || n_blk == 0) {
        gq.zero_();
        gk.zero_();
        return {gq, gk};
    }

    auto stream = at::hip::getCurrentHIPStream();
    bool use_mfma = (
        q_c.scalar_type() == torch::kBFloat16 &&
        k_c.scalar_type() == torch::kBFloat16 &&
        h_idx <= 4 &&
        d_dim <= 128 &&
        (d_dim % 16) == 0 &&
        is_16b_aligned(q_c.data_ptr()) &&
        is_16b_aligned(k_c.data_ptr())
    );

    if (use_mfma) {
        auto launch_gq = [&](auto k_dim_tag) {
            constexpr int kD = decltype(k_dim_tag)::value;
            int64_t blk_q = (tq + 31) / 32;
            int64_t max_k_blocks = std::max<int64_t>(1, n_blk / 32);
            int64_t split_k = std::min<int64_t>(max_k_blocks, std::max<int64_t>(1, 608 / std::max<int64_t>(1, blk_q * b)));
            split_k = std::min<int64_t>(split_k, 8);
            dim3 grid_q(static_cast<unsigned int>(blk_q), static_cast<unsigned int>(split_k), static_cast<unsigned int>(b));
            if (split_k == 1) {
                hipLaunchKernelGGL(
                    (qsa_indexer_bwd_gq_mfma_kernel<kD>),
                    grid_q, dim3(256), 0, stream,
                    gs_c.data_ptr<float>(), q_c.data_ptr<at::BFloat16>(), k_c.data_ptr<at::BFloat16>(),
                    gq.data_ptr<at::BFloat16>(), tq, h_idx, n_blk, split_k, static_cast<float>(scale), false
                );
            } else {
                auto partial_gq = torch::empty({split_k, b, tq, h_idx, kD}, gs_c.options());
                hipLaunchKernelGGL(
                    (qsa_indexer_bwd_gq_mfma_kernel<kD>),
                    grid_q, dim3(256), 0, stream,
                    gs_c.data_ptr<float>(), q_c.data_ptr<at::BFloat16>(), k_c.data_ptr<at::BFloat16>(),
                    partial_gq.data_ptr<float>(), tq, h_idx, n_blk, split_k, static_cast<float>(scale), true
                );
                int64_t q_v4_stride = (b * tq * h_idx * kD) >> 2;
                int red_q_blocks = static_cast<int>((q_v4_stride + 255) / 256);
                hipLaunchKernelGGL(
                    reduce_partial_f32_to_bf16_vec4_kernel,
                    dim3(red_q_blocks), dim3(256), 0, stream,
                    partial_gq.data_ptr<float>(), gq.data_ptr<at::BFloat16>(), split_k, q_v4_stride
                );
            }

            int64_t blk_k = (n_blk + 31) / 32;
            int64_t max_q_blocks = std::max<int64_t>(1, tq / 32);
            int64_t split_q = std::min<int64_t>(max_q_blocks, std::max<int64_t>(1, 608 / std::max<int64_t>(1, blk_k * b)));
            split_q = std::min<int64_t>(split_q, 16);
            dim3 grid_k(static_cast<unsigned int>(blk_k), static_cast<unsigned int>(split_q), static_cast<unsigned int>(b));
            if (split_q == 1) {
                hipLaunchKernelGGL(
                    (qsa_indexer_bwd_gk_mfma_kernel<kD>),
                    grid_k, dim3(256), 0, stream,
                    gs_c.data_ptr<float>(), q_c.data_ptr<at::BFloat16>(), k_c.data_ptr<at::BFloat16>(),
                    gk.data_ptr<at::BFloat16>(), tq, h_idx, n_blk, split_q, static_cast<float>(scale), false
                );
            } else {
                auto partial_gk = torch::empty({split_q, b, n_blk, kD}, gs_c.options());
                hipLaunchKernelGGL(
                    (qsa_indexer_bwd_gk_mfma_kernel<kD>),
                    grid_k, dim3(256), 0, stream,
                    gs_c.data_ptr<float>(), q_c.data_ptr<at::BFloat16>(), k_c.data_ptr<at::BFloat16>(),
                    partial_gk.data_ptr<float>(), tq, h_idx, n_blk, split_q, static_cast<float>(scale), true
                );
                int64_t k_v4_stride = (b * n_blk * kD) >> 2;
                int red_k_blocks = static_cast<int>((k_v4_stride + 255) / 256);
                hipLaunchKernelGGL(
                    reduce_partial_f32_to_bf16_vec4_kernel,
                    dim3(red_k_blocks), dim3(256), 0, stream,
                    partial_gk.data_ptr<float>(), gk.data_ptr<at::BFloat16>(), split_q, k_v4_stride
                );
            }
        };
        switch (d_dim) {
            case 16: launch_gq(std::integral_constant<int, 16>{}); break;
            case 32: launch_gq(std::integral_constant<int, 32>{}); break;
            case 48: launch_gq(std::integral_constant<int, 48>{}); break;
            case 64: launch_gq(std::integral_constant<int, 64>{}); break;
            case 80: launch_gq(std::integral_constant<int, 80>{}); break;
            case 96: launch_gq(std::integral_constant<int, 96>{}); break;
            case 112: launch_gq(std::integral_constant<int, 112>{}); break;
            default: launch_gq(std::integral_constant<int, 128>{}); break;
        }
    } else {
        auto q_f = q_c.to(torch::kFloat32);
        auto k_f = k_c.to(torch::kFloat32);
        auto gq_f = (q_c.scalar_type() == torch::kFloat32) ? gq : torch::empty_like(q_f);
        auto gk_f = (k_c.scalar_type() == torch::kFloat32) ? gk : torch::empty_like(k_f);
        dim3 blk(64, 4);
        dim3 grid_q(static_cast<unsigned int>((tq + 3) / 4), static_cast<unsigned int>(h_idx), static_cast<unsigned int>(b));
        dim3 grid_k(static_cast<unsigned int>((n_blk + 3) / 4), 1, static_cast<unsigned int>(b));
        hipLaunchKernelGGL(
            (qsa_indexer_bwd_generic_kernel<float>),
            grid_q, blk, 0, stream,
            gs_c.data_ptr<float>(), q_f.data_ptr<float>(), k_f.data_ptr<float>(),
            gq_f.data_ptr<float>(), gk_f.data_ptr<float>(), tq, h_idx, n_blk, d_dim, static_cast<float>(scale), true
        );
        hipLaunchKernelGGL(
            (qsa_indexer_bwd_generic_kernel<float>),
            grid_k, blk, 0, stream,
            gs_c.data_ptr<float>(), q_f.data_ptr<float>(), k_f.data_ptr<float>(),
            gq_f.data_ptr<float>(), gk_f.data_ptr<float>(), tq, h_idx, n_blk, d_dim, static_cast<float>(scale), false
        );
        if (q_c.scalar_type() != torch::kFloat32) gq = gq_f.to(q_c.scalar_type());
        if (k_c.scalar_type() != torch::kFloat32) gk = gk_f.to(k_c.scalar_type());
    }
    return {gq, gk};
}

}  // namespace qwen4_hip
