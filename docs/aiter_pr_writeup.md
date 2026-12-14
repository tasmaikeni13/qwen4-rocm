# Upstream PR Proposal for ROCm/aiter: Fused Online Softmax Cross Entropy (`softmax_ce`) on `gfx942`

Large vocabulary causal language models make standard PyTorch cross entropy surprisingly expensive on MI300X (`gfx942`). At `vocab_size = 248,320` (as in Qwen4), casting logits to FP32 for `F.cross_entropy` allocates roughly `1.0 GB` per `1024` tokens, and stock eager PyTorch spends `3.782 ms` per `1024 x 248,320` forward and backward pair. Even `torch.compile` still takes `1.346 ms`.

This document covers the two general purpose `gfx942` HIP kernels from [cross_entropy.hip](../csrc/cross_entropy.hip) isolated for upstreaming into `ROCm/aiter`:

1. `softmax_ce_fwd`: Single pass online softmax and log sum exp cross entropy directly over BF16 `[rows, vocab]` logits via 128 bit `uint4` loads (`8` BF16 values per instruction), returning `[rows]` FP32 per token losses without allocating an FP32 logits tensor.
2. `softmax_ce_grad_inplace`: Recomputes row log sum exp online from the BF16 logits and overwrites that BF16 buffer in place with `(softmax(x_i) - 1_{i == target}) * scale` packed via exact IEEE round to nearest even (`float_to_bf16_bits_rne`).

On `1024 x 248,320` BF16, the pair runs in `0.784 ms` on MI300X (`1,946.6 GB/s`), beating eager PyTorch by `4.83x` and `torch.compile` by `1.72x`.

## Why stock PyTorch and Inductor leave bandwidth behind

For `[1024, 248320]`:

* Eager `F.cross_entropy(logits.float(), targets)` casts the entire `508 MB` BF16 matrix into a `1,017 MB` FP32 copy, launches separate reductions for row maximum and shifted exponential sum, computes softmax probabilities in FP32, scatters target decrements, scales, and casts gradients back down to BF16 (`3.782 ms` combined).
* Inductor fuses elementwise ops into Triton kernels (`1.346 ms`), yet still burns extra register pressure and multiple global scans without native `wave64` `uint4` in place BF16 overwrite.
* Calling `softmax_ce_fwd` and `softmax_ce_grad_inplace` inside a chunked linear checkpoint wrapper (`chunked_linear_cross_entropy` in [cross_entropy.py](../src/qwen4_rocm/ops/cross_entropy.py)) bounds peak logits memory to a single chunk (`e.g.` `1024` tokens) in BF16. End to end on MI300X, chunked 248K CE paired with activation checkpointing drops peak HBM3 usage at `seq_len = 8192` from `61.98 GB` to `25.22 GB` while reducing step time from `0.949s` to `0.757s`.

## Kernel architecture on CDNA3 (`gfx942`)

One workgroup of `512` threads (`8` `wave64` wavefronts) processes one row (`grid = rows`):

1. **Online `{m, d}` pass with `uint4` loads (`kAlignedVec8`)**:
   When `(vocab_size & 7) == 0` and row pointers are 16 byte aligned, threads stride across the row loading `uint4` (`8` BF16 elements). Each thread tracks the tile maximum `vmax` across the 8 unpacked floats, rescales its running denominator `d`, and folds `sum8` into `OnlineMD{m, d}`. Remaining tail elements or odd vocab shapes take the scalar `kAlignedVec8 = false` branch safely.
2. **CDNA3 `wave64` shuffle + 128 byte LDS reduction (`block_reduce_online_md`)**:
   Threads exchange `{m, d}` across 64 lanes via `__shfl_xor(..., offset, 64)` (`offset = 32, 16, 8, 4, 2, 1`). Wave leaders write their partial `{m, d}` to two 16 float LDS arrays (`128` bytes total per workgroup, leaving CU occupancy unconstrained), wave 0 reduces across active waves, and the final row `{m, d}` broadcasts to all threads.
3. **Zero allocation forward & in place BF16 RNE backward**:
   * `softmax_ce_fwd` checks ignored targets early (`target < 0 || target >= vocab_size`, returning `0.0f` for `ignore_index = -100`) and writes `logf(row_md.d) + row_md.m - target_val` in FP32.
   * `softmax_ce_grad_inplace` repeats the `uint4` online scan to recover `row_max` and `inv_sum = 1.0f / row_md.d`, then reads `uint4` chunks once more, evaluates `expf(x - row_max) * inv_sum`, subtracts `1.0f` where `col == target`, scales by `grad_loss / valid_tokens`, rounds via branchless `float_to_bf16_bits_rne`, and stores `uint4` back into `logits` in place.

## MI300X benchmarks and roofline placement

Measured via [bench_kernels.py](../scripts/bench_kernels.py) on 1x MI300X (`5,300 GB/s` HBM3 theoretical peak) at `[1024, 248320]` BF16 (`1,525.7 MB` algorithmic HBM traffic across 1 BF16 read in forward plus 1 BF16 read and 1 in place BF16 write in backward):

| Path | Fwd + Bwd (ms) | Speedup vs Eager | Speedup vs `torch.compile` | Effective BW (GB/s) | % of 5.3 TB/s Peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager `F.cross_entropy` | 3.782 | 1.00x | 0.36x | 403.4 | 7.6% |
| `torch.compile` (Inductor) | 1.346 | 2.81x | 1.00x | 1,133.4 | 21.4% |
| Custom `gfx942` HIP | 0.784 | 4.83x | 1.72x | 1,946.6 | 36.7% |

At `1.33 FLOP/B` arithmetic intensity, the kernel sits squarely in the memory and transcendental bound regime (`36.7%` of theoretical HBM3 peak), limited primarily by the repeated `expf` evaluations across `248K` columns rather than data movement.

## Numerical parity and edge cases

Tested in [test_hip_kernels.py](../tests/test_hip_kernels.py) across BF16 and FP32 for both aligned (`[97, 2048, 4096]`) and unaligned odd vocabularies (`[64, 512, 5003]` with `ignore_index = -100` on every 7th token):

* Forward loss matches PyTorch FP32 `F.cross_entropy(..., ignore_index=-100)` within `atol=2e-2, rtol=1e-3` (BF16) and `atol=1e-4` (FP32).
* Both activation gradients (`dx`) and weight gradients (`dw`) match PyTorch FP32 reference gradients with cosine similarity `> 0.999` across every tested configuration.

## Integration path for `ROCm/aiter`

1. Place `OnlineMD`, `block_reduce_online_md`, `softmax_ce_fwd_bf16_kernel`, and `softmax_ce_grad_inplace_bf16_kernel` under `aiter/csrc/kernels/` with `__AMDGCN_WAVEFRONT_SIZE` parameterization if RDNA `wave32` support is desired alongside `gfx942`/`gfx940` `wave64`.
2. Add an FP16 type specialization sharing the exact same `uint4` unpacking path (only converting 16 bit loads/stores to `__half`).
3. Pair with an optional `aiter` `hipBLASLt` chunked LM head helper so `[chunk_rows, hidden] @ [hidden, vocab]` outputs flow directly into `softmax_ce_fwd` and `softmax_ce_grad_inplace` without retaining logits across microbatch steps.
