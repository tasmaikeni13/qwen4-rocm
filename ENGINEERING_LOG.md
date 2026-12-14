# Engineering Log — `qwen4-rocm`

Target hardware: 1x AMD Instinct MI300X VF (`gfx942:sramecc+:xnack-`, 192 GB HBM3, 20-core Intel Xeon Platinum 8568Y+ host, 235 GiB RAM), ROCm 10.2.0 / HIP 7.17.26434, PyTorch `2.15.0+rocm10.2.0`, Transformers `5.27.1`.

## Milestone 1: Environment & Official Reference Audit
- **ROCm 10.2 PyTorch + HIP C++ toolchain:** Installed `torch==2.15.0+rocm10.2.0`, `amd-torch-device-gfx942`, and `triton==3.9.0+git0a6e13e6.rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`. Confirmed `torch.utils.cpp_extension` compiles `.hip` extensions for `--offload-arch=gfx942` once `python3.12-dev`, `ninja-build`, `--rocm-path=/opt/rocm/core-10.2`, and the SDK AMDGCN bitcode path are passed explicitly (otherwise clang++ fails to locate `thrust/complex.h` and `oclc_*.bc`).
- **Official checkpoint layout (`Qwen/Qwen4-35B-A3B`):**
  - 40 decoder layers (`3:1` cadence of Gated DeltaNet and QSA, 16Q/2KV heads of dim 256, partial RoPE 0.25 with interleaved M-RoPE `[11, 11, 10]`, 4-token compressed block MQA indexer with budget 2048, 256 routed top-8 + 1 sigmoid-gated shared expert).
  - 4-stream rank-256 Hyper-Connections (`hc_count=4`, `hc_lowrank=256`) with zero-centered grouped RMSNorm `(1 + w)`.
  - Layer-2 Engram/PLE (`ple_layer_ids=[2]`, 0-indexed layer 1): `160,003,584 x 128` BF16 table stored across 128 shards (`~40.96 GB` total). Because `ulimit -l` on this host is `30.9 GB`, keeping the 41 GB table in standard pageable host RAM and copying only the per-batch gathered `[B*T, 16, 128]` tensor through a small pinned staging buffer avoids `RLIMIT_MEMLOCK` failures while freeing ~41 GB of HBM3.
  - 27-layer Vision Transformer (`1152` hidden, `16px` patches, `2x2` merger -> `2048`) and 1-layer HC-aware MTP head (`mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.layers.0` QSA+MoE, `mtp.hyper_connection_mixer`).
- **Linear attention backend check:** `fla-org/flash-linear-attention==0.6.1` stalled during Triton autotuning on ROCm 10.2 `gfx942` (`timeout 20s` hit on `chunk_gated_delta_rule`). Verified standalone `triton 3.9` and `torch.compile` run cleanly; implemented pure-PyTorch UT-transform chunkwise + recurrent GDN with strict THD `cu_seqlens` boundary isolation and scheduled GDN for profiling against custom `gfx942` HIP kernels.
