# qwen4-rocm

PyTorch and custom `gfx942` HIP implementation of `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) running training, multimodal LoRA finetuning, packed sequence batches, NVFP4 KV caching, and Multi Token Prediction speculative decoding on 1x AMD Instinct MI300X (192 GiB HBM3).

Built against the exact HF BF16 and FP8 weight layout on ROCm `7.17` (`PyTorch 2.15.0+rocm10.2.0`, AMD clang `24.0`), without relying on external Triton recurrent libraries for correctness parity.

## Scope on 1x MI300X

Everything that runs and verifies cleanly on a single 192 GiB MI300X GPU is implemented here:

* Full 40 layer hybrid decoder: 30 Gated DeltaNet (`linear_attention`) layers interleaved with 10 Qwen Sparse Attention (`indexed_attention`) layers, 4 stream rank 256 Hyper Connections (`GatedResidual`), 256 routed top 8 MoE + 1 sigmoid gated shared expert per layer, and Layer 2 Engram (`PLELayer`) with PCIe host offloading (`~41 GB` in system RAM).
* Native resolution 27 layer Vision Transformer (`patch_size=16`, `temporal_patch_size=2`, bilinear spatial position interpolation, 2D axial RoPE, 2x2 merger) and interleaved 3 axis MRoPE (`[11, 11, 10]`).
* 1 layer QSA + MoE + HC Multi Token Prediction (`mtp`) head for both joint pretraining loss and `k=3` speculative decoding with exact GDN/PLE state rollback.
* Zero leakage packed THD sequences (`cu_seqlens`, `seq_idx`), chunked `248,320` vocab online softmax cross entropy, activation checkpointing, and NVFP4 (`E2M1` + 16 element block `E4M3FN` scale) QSA KV cache pack/unpack.
* Custom `gfx942` (`wave64`) HIP C++ kernels with branchless `float_to_bf16_bits_rne` and automatic fallback to PyTorch when built on CPU or `QWEN4_DISABLE_HIP=1`.

Intentionally out of scope on 1x GPU: multi GPU Expert Parallelism (`EP` all to all), Context Parallelism (`CP`), and multi node `FSDP2` sharding.

## Architecture and Weight Parity

All tensor comparisons were run on MI300X against official `transformers` (`Qwen4MoeForConditionalGeneration` + `MtpModel`, with `fla` disabled so HF executes exact FP32 DeltaNet math rather than Triton TF32 approximations) via [scripts/verify_parity.py](scripts/verify_parity.py) and logged in [logs/proof1_parity.json](logs/proof1_parity.json).

| Checkpoint & Input Case | Max Abs Diff | Cosine Sim | Top 1 Match | Reference IDs |
| --- | ---: | ---: | ---: | --- |
| `Qwen/Qwen4-35B-A3B` (BF16) text prompt | `0.0` | `0.999975` | `1.0` | `550 == 550` |
| `Qwen/Qwen4-35B-A3B` (BF16) 27L vision pooler (`256x256`) | `0.0` | `0.999990` | `n/a` | pooler features |
| `Qwen/Qwen4-35B-A3B` (BF16) image VQA (`256x256`) | `0.0` | `0.999977` | `1.0` | `27775 == 27775` |
| `Qwen/Qwen4-35B-A3B` (BF16) dynamic res image (`448x320`) | `0.0` | `0.999978` | `1.0` | `760 == 760` |
| `Qwen/Qwen4-35B-A3B` (BF16) 1 layer MTP (`t+2`) | `0.0` | `0.999981` | `1.0` | `23338 == 23338` (`" Eigen"`) |
| `Qwen/Qwen4-35B-A3B-FP8` (`128x128` block dequant) text | `5.125` | `0.957610` | `1.0` | `550 == 550` |
| `Qwen/Qwen4-35B-A3B-FP8` (`128x128` block dequant) image | `5.375` | `0.949381` | `1.0` | `27775 == 27775` |

On the BF16 checkpoint (`1305` loaded tensors), zero deviation (`max_abs = 0.0`) holds across text, 27 layer vision encoder, square and non square MRoPE image inputs, host offloaded Layer 2 Engram, and the 1 layer MTP head.

## Setup and `gfx942` Build

Tested environment on 1x MI300X VF (`205.82 GB` decimal / `192 GiB` HBM3):

* PyTorch `2.15.0+rocm10.2.0` (`HIP 7.17.26434`, AMD clang `24.0.0git`)
* `transformers 5.27.1`, `datasets 5.2.0`, `safetensors`, `huggingface-hub`, `peft`

Editable install plus inplace compilation of `qwen4_rocm._C_hip`:

```bash
git clone https://github.com/tasmaikeni13/qwen4-rocm.git
cd qwen4-rocm
pip install --no-build-isolation -e .
QWEN4_ROCM_BUILD_EXT=1 PYTORCH_ROCM_ARCH=gfx942 python setup.py build_ext --inplace
```

The `setup.py` builder discovers `/opt/rocm` and ROCm wheel device bitcode paths and injects `-isystem` before `torch.utils.cpp_extension` runs `hipify` + `hipcc`, preventing compiler warnings across `csrc/*.hip`. If the compiled `_C_hip` extension is absent (or `QWEN4_DISABLE_HIP=1`), PyTorch reference paths run automatically.

## Custom `gfx942` HIP Kernels

Profiler runs of an 8 layer multimodal packed training step (`seq_len=2048`, [scripts/profile_step.py](scripts/profile_step.py)) showed `273.33 ms` of GPU self time spent inside small RMSNorm, SiLU, sigmoid, residual broadcasting, and reduction ops out of `616.17 ms` total device time.

Four custom HIP C++ sources target those bottlenecks directly for CDNA3 `wave64`:

1. `csrc/hyper_connection.hip`: `hc_grouped_rmsnorm` (4 stream per group `2048` RMSNorm with `(1 + w)`, `float4` partial `dw` accumulators to `uint4` vectorized loads), `hc_gate_mix` (2D grid `vec8_hc4` forward and backward fusion of `W_up` sigmoid read gating and weighted stream reduction), and `hc_combine` (`block_output * inject_weights + hyper_input` fwd/bwd).
2. `csrc/cross_entropy.hip`: `softmax_ce_fwd` and `softmax_ce_grad_inplace` executing single pass `OnlineMD{m, d}` via `uint4` loads (`8` BF16 elements per instruction), `wave64` `__shfl_xor` + `128` byte LDS reduction, exact ignore masking (`-100`), and branchless RNE overwrite in place (see [docs/aiter_pr_writeup.md](docs/aiter_pr_writeup.md)).
3. `csrc/qsa_indexer.hip`: `qsa_indexer_fwd` and templated `<kD>` `qsa_indexer_bwd` (`ReLU(Q @ K^T) * scale` reduced across `4` indexer heads using `mfma_f32_16x16x16bf16_1k`, register resident `Q`/`K` tiles, `0` private scratch spills, `25` to `26 KB` LDS, and `split_k`/`split_q` grids scaled to 304 MI300X CUs).
4. `csrc/quant_kv.hip`: `nvfp4_pack_kv` and `nvfp4_unpack_kv` packing QSA KV heads into `4 bit` `E2M1` pairs + 16 element block `E4M3FN` scales (`3.56x` KV footprint reduction).

![Custom gfx942 HIP Kernel Speedups and MI300X Roofline](assets/plots/kernel_benchmarks_roofline.png)

Measured forward + backward latencies on MI300X via [scripts/bench_kernels.py](scripts/bench_kernels.py) against eager PyTorch and `torch.compile` (`5,300 GB/s` HBM3 peak):

| Kernel (Fwd + Bwd / Pack + Unpack) | Eager (ms) | `torch.compile` (ms) | HIP `gfx942` (ms) | vs Eager | vs Compile | Effective BW / TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hc_grouped_rmsnorm` (`4096 x 4 x 2048`) | `1.164` | `0.148` | `0.095` | `12.27x` | `1.56x` | `3,537.9 GB/s` (`66.8%` HBM3) |
| `hc_gate_mix` (`4096 x 4 x 2048`) | `0.806` | `0.106` | `0.113` | `7.14x` | `0.94x` | `3,865.1 GB/s` (`72.9%` HBM3) |
| `hc_combine` (`4096 x 4 x 2048`) | `0.251` | `0.080` | `0.062` | `4.03x` | `1.29x` | `4,041.9 GB/s` (`76.3%` HBM3) |
| `softmax_ce_248k` (`1024 x 248320`) | `3.814` | `1.321` | `0.771` | `4.94x` | `1.71x` | `1,978.2 GB/s` (`37.3%` HBM3) |
| `qsa_indexer_4k` (`1 x 4096 x 4 x 128`) | `0.997` | `0.562` | `0.230` | `4.33x` | `2.44x` | `55.9 TF` (`3.8%` HBM3) |
| `qsa_indexer_16k` (`1 x 16384 x 4 x 128`) | `16.207` | `9.002` | `2.760` | `5.87x` | `3.26x` | `74.7 TF` (`4.0%` HBM3) |
| `nvfp4_kv` (`1 x 16 x 4096 x 256`) | `1.813` | `0.133` | `0.056` | `32.63x` | `2.40x` | `1,934.3 GB/s` (`36.5%` HBM3) |

In standalone microbenchmarks `hc_gate_mix` HIP beats `torch.compile` on forward (`0.037 ms` vs `0.049 ms`, `1.32x`) and backward (`1.15x`), while the paired fwd+bwd benchmark sits within `7 us` launch/clock variance (`0.113 ms` vs `0.106 ms`). On the full 8 layer step profile (`seq_len=2048`), turning on `--use-hip` lowers elementwise + norm self device time from `273.33 ms` to `235.34 ms` and total device self time from `616.17 ms` to `573.23 ms`, while host dispatch and unfused active expert GEMMs keep wall step latency nearly flat (`368.60 ms` to `366.87 ms`).

## End to End Verification Proofs

### 1. Proxy Pretraining on Streaming `HuggingFaceFW/fineweb-edu`

[configs/proxy_tiny_pretrain.json](configs/proxy_tiny_pretrain.json) exposes every scaling knob in `Qwen4TextConfig` (`8` layers, `hidden_size=512`, `16` routed experts `top 4`, `hc_count=4`, `ple_offload_to_host=false`, `vocab_size=248320`, `1` MTP layer; `356.84M` total params).

```bash
python -m qwen4_rocm.train.pretrain_proxy \
  --config configs/proxy_tiny_pretrain.json \
  --steps 120 --batch-size 4 --seq-len 512 \
  --out-dir logs/proxy_pretrain --use-hip
```

![FineWeb Edu 356.8M Proxy Pretraining Convergence](assets/plots/pretrain_proxy_convergence.png)

* Finished `120` optimizer steps in `36.9s` (`FineWeb-Edu` streaming `sample-10BT`).
* CE loss fell from `12.476` (step 1) to `7.507` at step 100 and `7.612` at step 120; MTP loss followed from `12.457` to `7.824`.
* All `16/16` layer 0 MoE experts stayed active (`router_entropy_norm` moving gently from `0.996` to `0.970`) and Hyper Connection injection weight std grew cleanly (`0.0127` to `0.0145`) with gradients clipped at `1.0`.

### 2. Packed THD Sequence Isolation and 248K CE + AC Memory Scaling

[scripts/verify_packed_and_memory.py](scripts/verify_packed_and_memory.py) packs 3 heterogeneous documents into a single THD batch (`cu_seqlens`, `seq_idx`, `position_ids`) across GDN, Layer 2 Engram, and QSA, then sweeps 4 layer `248,320` vocab training up to `16,384` tokens.

```bash
python scripts/verify_packed_and_memory.py --out logs/proof3_packed_memory.json
```

* Cross document forward and backward leakage per packed document: `[5.96e-7, 4.77e-7, 5.36e-7]` (BF16 numerical floor).
* At `seq_len=8192`, `chunked_linear_cross_entropy` (`chunk_size=1024`) plus activation checkpointing cut peak HBM3 from `61.98 GB` (`0.949s/step`) down to `25.22 GB` (`0.757s/step`), and kept `seq_len=16384` at `39.70 GB` (`2.413s/step`). Standard FP32 logits CE is skipped above `8192` to prevent avoidable OOM during automated checks.

### 3. Full `Qwen/Qwen4-35B-A3B` Multimodal LoRA Finetuning on `mmoukouba/MedPix-VQA`

```bash
python -m qwen4_rocm.train.finetune_vlm \
  --config configs/lora_medpix_mi300x.json \
  --out-dir logs/medpix_lora --use-hip
```

![Qwen4 35B A3B MedPix VQA LoRA Curve and Footprint](assets/plots/medpix_lora_vlm.png)

* Loads all `35.49B` GPU parameters (plus `~41 GB` Layer 2 Engram offloaded to host RAM) and wraps `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,out_proj}`, and `visual.merger.linear_fc{1,2}` with rank 8 LoRA (`5.78M` trainable params).
* Runs `45` optimizer steps (`grad_accum_steps=4`, `max_seq_len=1536`, `chunked_ce_chunk_size=4096`) in `1,162.1s`, holding peak VRAM at `73.95 GB / 192 GiB`.
* Assistant span CE loss drops from `2.708` (step 1) and `3.346` (step 3) to `1.322` (step 28) / `1.330` (step 41) (`1.68` 5 step moving avg at step 45). After 45 steps (`180` examples), held out MedPix validation predictions shift away from verbose markdown essays into concise MedPix clinical sentence format (`"The imaging results show ..."`), though medical visual accuracy naturally needs a longer multi epoch schedule beyond this 45 step smoke test.

### 4. Stateful Hybrid Decode, NVFP4 KV Compression, and MTP Speculative Decoding

```bash
python scripts/verify_decode_and_mtp.py \
  --model Qwen/Qwen4-35B-A3B --max-new-tokens 48 \
  --out logs/proof5_decode_mtp.json --use-hip
```

![248K Scaling and 35B Stateful Decode](assets/plots/memory_and_decode_scaling.png)

* Pure BF16 greedy decode (`48` new tokens on `41` prompt tokens): `8.47 tok/s` (`5.547s` decode).
* NVFP4 QSA KV decode: `8.62 tok/s` (`5.452s` decode) while compressing a `4096` token 10 layer QSA KV buffer from `83.89 MB` down to `23.59 MB` (`3.56x`).
* MTP `k=3` speculative decoding: `11.86 tok/s` (`3.964s` decode, `1.40x` over BF16 baseline), accepting `29 / 52 = 55.8%` drafted tokens with exact token for token greedy identity (`mtp_exact_greedy_match = true`) verified via GDN + Layer 2 Engram state rollback inside [HybridCache](src/qwen4_rocm/engine/cache.py).

## Repository Layout

```text
qwen4-rocm/
  csrc/                     gfx942 HIP kernels (cross_entropy, hyper_connection, qsa_indexer, quant_kv)
  configs/                  Official 35B config, 356M FineWeb proxy config, MedPix MI300X LoRA config
  src/qwen4_rocm/
    model/                  GDN, QSA, 4 stream HC, MoE, Layer 2 Engram (CPU offload), ViT, MRoPE, MTP, loader
    ops/                    HIP extension loader, chunked 248K CE autograd, HC/QSA/NVFP4 wrappers
    data/                   THD document packer and Qwen4 chat/vision processor wrapper
    engine/                 HybridCache (GDN/PLE rollback + NVFP4 KV) and stateful/speculative generator
    train/                  FineWeb-Edu proxy pretrainer, MedPix-VQA LoRA trainer, minimal LoRA adapter
  scripts/                  HF parity check, step profiler, kernel roofline bench, memory/decode proofs, plotters
  tests/                    PyTorch + HIP kernel, packing, CE, Engram, MTP, NVFP4 unit and integration tests
  docs/aiter_pr_writeup.md  ROCm/aiter upstream proposal for fused gfx942 online softmax cross entropy
```

## Running Tests and Benchmarks

Run the full test suite (hardware tests run on ROCm when present and exercise every kernel, packing boundary, chunked CE gradient, Engram offload path, NVFP4 pack/unpack, and MTP speculative rollback):

```bash
pytest tests -v
```

Reproduce microbenchmarks, profiling, and plots:

```bash
python scripts/bench_kernels.py --out logs/kernel_benchmarks.json
python scripts/profile_step.py --seq-len 2048 --use-hip --out logs/profile_hip.json
python scripts/make_plots.py
```

Licensed under Apache 2.0 ([LICENSE](LICENSE), Copyright 2026 Tasmai Keni).
