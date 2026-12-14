#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include "gfx942_common.hiph"

namespace qwen4_hip {

namespace {

struct OnlineMD {
    float m;
    float d;
};

__device__ __forceinline__ OnlineMD combine_online(OnlineMD a, OnlineMD b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float m_new = fmaxf(a.m, b.m);
    float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
    return {m_new, d_new};
}

__device__ __forceinline__ OnlineMD block_reduce_online_md(OnlineMD state, float* lds_m, float* lds_d) {
#pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        OnlineMD other{__shfl_xor(state.m, offset, kWaveSize), __shfl_xor(state.d, offset, kWaveSize)};
        state = combine_online(state, other);
    }
    int lane = threadIdx.x & (kWaveSize - 1);
    int wave = threadIdx.x / kWaveSize;
    int num_waves = (blockDim.x + kWaveSize - 1) / kWaveSize;
    if (lane == 0) {
        lds_m[wave] = state.m;
        lds_d[wave] = state.d;
    }
    __syncthreads();
    if (wave == 0) {
        OnlineMD wave_state = (lane < num_waves) ? OnlineMD{lds_m[lane], lds_d[lane]} : OnlineMD{-INFINITY, 0.0f};
#pragma unroll
        for (int offset = 32; offset >= 1; offset >>= 1) {
            OnlineMD other{__shfl_xor(wave_state.m, offset, kWaveSize), __shfl_xor(wave_state.d, offset, kWaveSize)};
            wave_state = combine_online(wave_state, other);
        }
        if (lane == 0) {
            lds_m[0] = wave_state.m;
            lds_d[0] = wave_state.d;
        }
    }
    __syncthreads();
    return {lds_m[0], lds_d[0]};
}

// Single-pass online softmax CE forward over BF16 [rows, vocab] using 128-bit uint4 reads
template <bool kAlignedVec8>
__global__ void softmax_ce_fwd_bf16_kernel(
    const at::BFloat16* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ row_losses,
    int64_t rows,
    int64_t vocab_size
) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int64_t target = targets[row];
    if (target < 0 || target >= vocab_size) {
        if (threadIdx.x == 0) row_losses[row] = 0.0f;
        return;
    }

    const at::BFloat16* row_ptr = logits + row * vocab_size;
    OnlineMD local{-INFINITY, 0.0f};

    if constexpr (kAlignedVec8) {
        int64_t num_vecs = vocab_size >> 3;
        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
        for (int64_t v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            uint4 packed = vec_ptr[v];
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&packed);
            float x[8];
            float vmax = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[i] = bf16_bits_to_float(u[i]);
                vmax = fmaxf(vmax, x[i]);
            }
            float m_new = fmaxf(local.m, vmax);
            float sum8 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum8 += expf(x[i] - m_new);
            }
            local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + sum8) : sum8;
            local.m = m_new;
        }
        for (int64_t c = (num_vecs << 3) + threadIdx.x; c < vocab_size; c += blockDim.x) {
            float x = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(row_ptr)[c]);
            float m_new = fmaxf(local.m, x);
            local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + expf(x - m_new)) : expf(x - m_new);
            local.m = m_new;
        }
    } else {
        for (int64_t c = threadIdx.x; c < vocab_size; c += blockDim.x) {
            float x = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(row_ptr)[c]);
            float m_new = fmaxf(local.m, x);
            local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + expf(x - m_new)) : expf(x - m_new);
            local.m = m_new;
        }
    }

    __shared__ float lds_m[16];
    __shared__ float lds_d[16];
    OnlineMD row_md = block_reduce_online_md(local, lds_m, lds_d);
    if (threadIdx.x == 0) {
        float target_val = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(row_ptr)[target]);
        row_losses[row] = logf(row_md.d) + row_md.m - target_val;
    }
}

__global__ void softmax_ce_fwd_fp32_kernel(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ row_losses,
    int64_t rows,
    int64_t vocab_size
) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int64_t target = targets[row];
    if (target < 0 || target >= vocab_size) {
        if (threadIdx.x == 0) row_losses[row] = 0.0f;
        return;
    }

    const float* row_ptr = logits + row * vocab_size;
    OnlineMD local{-INFINITY, 0.0f};
    for (int64_t c = threadIdx.x; c < vocab_size; c += blockDim.x) {
        float x = row_ptr[c];
        float m_new = fmaxf(local.m, x);
        local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + expf(x - m_new)) : expf(x - m_new);
        local.m = m_new;
    }
    __shared__ float lds_m[16];
    __shared__ float lds_d[16];
    OnlineMD row_md = block_reduce_online_md(local, lds_m, lds_d);
    if (threadIdx.x == 0) {
        row_losses[row] = logf(row_md.d) + row_md.m - row_ptr[target];
    }
}

// In-place online softmax + target subtraction + scaling for BF16 [rows, vocab]:
// Eliminates intermediate FP32 logits tensor allocation completely.
template <bool kAlignedVec8>
__global__ void softmax_ce_grad_inplace_bf16_kernel(
    at::BFloat16* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float scale,
    int64_t rows,
    int64_t vocab_size
) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int64_t target = targets[row];
    at::BFloat16* row_ptr = logits + row * vocab_size;

    OnlineMD local{-INFINITY, 0.0f};
    if constexpr (kAlignedVec8) {
        int64_t num_vecs = vocab_size >> 3;
        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
        for (int64_t v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            uint4 packed = vec_ptr[v];
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&packed);
            float x[8];
            float vmax = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                x[i] = bf16_bits_to_float(u[i]);
                vmax = fmaxf(vmax, x[i]);
            }
            float m_new = fmaxf(local.m, vmax);
            float sum8 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum8 += expf(x[i] - m_new);
            }
            local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + sum8) : sum8;
            local.m = m_new;
        }
        for (int64_t c = (num_vecs << 3) + threadIdx.x; c < vocab_size; c += blockDim.x) {
            float x = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(row_ptr)[c]);
            float m_new = fmaxf(local.m, x);
            local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + expf(x - m_new)) : expf(x - m_new);
            local.m = m_new;
        }
    } else {
        for (int64_t c = threadIdx.x; c < vocab_size; c += blockDim.x) {
            float x = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(row_ptr)[c]);
            float m_new = fmaxf(local.m, x);
            local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + expf(x - m_new)) : expf(x - m_new);
            local.m = m_new;
        }
    }

    __shared__ float lds_m[16];
    __shared__ float lds_d[16];
    OnlineMD row_md = block_reduce_online_md(local, lds_m, lds_d);
    float inv_sum = (row_md.d > 0.0f) ? (1.0f / row_md.d) : 0.0f;
    float row_max = row_md.m;

    if constexpr (kAlignedVec8) {
        int64_t num_vecs = vocab_size >> 3;
        uint4* vec_ptr = reinterpret_cast<uint4*>(row_ptr);
        for (int64_t v = threadIdx.x; v < num_vecs; v += blockDim.x) {
            uint4 packed = vec_ptr[v];
            uint16_t* u = reinterpret_cast<uint16_t*>(&packed);
            int64_t base_col = v << 3;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = expf(bf16_bits_to_float(u[i]) - row_max) * inv_sum;
                if (base_col + i == target) p -= 1.0f;
                u[i] = float_to_bf16_bits_rne(p * scale);
            }
            vec_ptr[v] = packed;
        }
        for (int64_t c = (num_vecs << 3) + threadIdx.x; c < vocab_size; c += blockDim.x) {
            uint16_t* u_ptr = reinterpret_cast<uint16_t*>(row_ptr);
            float p = expf(bf16_bits_to_float(u_ptr[c]) - row_max) * inv_sum;
            if (c == target) p -= 1.0f;
            u_ptr[c] = float_to_bf16_bits_rne(p * scale);
        }
    } else {
        uint16_t* u_ptr = reinterpret_cast<uint16_t*>(row_ptr);
        for (int64_t c = threadIdx.x; c < vocab_size; c += blockDim.x) {
            float p = expf(bf16_bits_to_float(u_ptr[c]) - row_max) * inv_sum;
            if (c == target) p -= 1.0f;
            u_ptr[c] = float_to_bf16_bits_rne(p * scale);
        }
    }
}

__global__ void softmax_ce_grad_inplace_fp32_kernel(
    float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float scale,
    int64_t rows,
    int64_t vocab_size
) {
    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int64_t target = targets[row];
    float* row_ptr = logits + row * vocab_size;

    OnlineMD local{-INFINITY, 0.0f};
    for (int64_t c = threadIdx.x; c < vocab_size; c += blockDim.x) {
        float x = row_ptr[c];
        float m_new = fmaxf(local.m, x);
        local.d = (local.d > 0.0f) ? (local.d * expf(local.m - m_new) + expf(x - m_new)) : expf(x - m_new);
        local.m = m_new;
    }

    __shared__ float lds_m[16];
    __shared__ float lds_d[16];
    OnlineMD row_md = block_reduce_online_md(local, lds_m, lds_d);
    float inv_sum = (row_md.d > 0.0f) ? (1.0f / row_md.d) : 0.0f;
    float row_max = row_md.m;

    for (int64_t c = threadIdx.x; c < vocab_size; c += blockDim.x) {
        float p = expf(row_ptr[c] - row_max) * inv_sum;
        if (c == target) p -= 1.0f;
        row_ptr[c] = p * scale;
    }
}

}  // namespace

torch::Tensor softmax_ce_fwd(
    const torch::Tensor& logits,
    const torch::Tensor& targets
) {
    c10::DeviceGuard guard(logits.device());
    auto log_c = logits.contiguous();
    auto tgt_c = targets.to(torch::kInt64).contiguous();
    int64_t rows = log_c.size(0);
    int64_t vocab_size = log_c.size(1);

    auto losses = torch::empty({rows}, log_c.options().dtype(torch::kFloat32));
    auto stream = at::hip::getCurrentHIPStream();
    int threads = 512;

    if (log_c.scalar_type() == torch::kBFloat16) {
        bool aligned = (vocab_size & 7) == 0 && (reinterpret_cast<uintptr_t>(log_c.data_ptr()) & 15ULL) == 0ULL;
        if (aligned) {
            hipLaunchKernelGGL(
                softmax_ce_fwd_bf16_kernel<true>,
                dim3(static_cast<unsigned int>(rows)), dim3(threads), 0, stream,
                log_c.data_ptr<at::BFloat16>(), tgt_c.data_ptr<int64_t>(), losses.data_ptr<float>(),
                rows, vocab_size
            );
        } else {
            hipLaunchKernelGGL(
                softmax_ce_fwd_bf16_kernel<false>,
                dim3(static_cast<unsigned int>(rows)), dim3(threads), 0, stream,
                log_c.data_ptr<at::BFloat16>(), tgt_c.data_ptr<int64_t>(), losses.data_ptr<float>(),
                rows, vocab_size
            );
        }
    } else {
        auto log_f = log_c.to(torch::kFloat32);
        hipLaunchKernelGGL(
            softmax_ce_fwd_fp32_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(threads), 0, stream,
            log_f.data_ptr<float>(), tgt_c.data_ptr<int64_t>(), losses.data_ptr<float>(),
            rows, vocab_size
        );
    }
    return losses;
}

torch::Tensor softmax_ce_grad_inplace(
    torch::Tensor logits,
    const torch::Tensor& targets,
    double scale
) {
    c10::DeviceGuard guard(logits.device());
    auto tgt_c = targets.to(torch::kInt64).contiguous();
    auto log_c = logits.is_contiguous() ? logits : logits.contiguous();
    int64_t rows = log_c.size(0);
    int64_t vocab_size = log_c.size(1);
    auto stream = at::hip::getCurrentHIPStream();
    int threads = 512;

    if (log_c.scalar_type() == torch::kBFloat16) {
        bool aligned = (vocab_size & 7) == 0 && (reinterpret_cast<uintptr_t>(log_c.data_ptr()) & 15ULL) == 0ULL;
        if (aligned) {
            hipLaunchKernelGGL(
                softmax_ce_grad_inplace_bf16_kernel<true>,
                dim3(static_cast<unsigned int>(rows)), dim3(threads), 0, stream,
                log_c.data_ptr<at::BFloat16>(), tgt_c.data_ptr<int64_t>(),
                static_cast<float>(scale), rows, vocab_size
            );
        } else {
            hipLaunchKernelGGL(
                softmax_ce_grad_inplace_bf16_kernel<false>,
                dim3(static_cast<unsigned int>(rows)), dim3(threads), 0, stream,
                log_c.data_ptr<at::BFloat16>(), tgt_c.data_ptr<int64_t>(),
                static_cast<float>(scale), rows, vocab_size
            );
        }
    } else {
        auto log_f = (log_c.scalar_type() == torch::kFloat32) ? log_c : log_c.to(torch::kFloat32);
        hipLaunchKernelGGL(
            softmax_ce_grad_inplace_fp32_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(threads), 0, stream,
            log_f.data_ptr<float>(), tgt_c.data_ptr<int64_t>(),
            static_cast<float>(scale), rows, vocab_size
        );
        if (log_c.scalar_type() != torch::kFloat32) {
            log_c.copy_(log_f.to(log_c.scalar_type()));
        }
    }
    return log_c;
}

}  // namespace qwen4_hip
