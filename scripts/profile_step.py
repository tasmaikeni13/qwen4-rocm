"""Profile a realistic multimodal + packed forward/backward training step on MI300X (gfx942).

Runs PyTorch profiler (CUDA/HIP kernel breakdown grouped by operator/module) and
outputs top GPU-time bottlenecks so custom HIP C++ kernels target genuine measured
hotspots rather than guesses.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from qwen4_rocm.config import Qwen4Config
from qwen4_rocm.data.packing import pack_documents_thd
from qwen4_rocm.model.qwen4 import Qwen4ForConditionalGeneration


def _profile_cfg(offload_engram: bool = False) -> Qwen4Config:
    return Qwen4Config.from_dict(
        {
            "language_model_only": False,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 8,
                "full_attention_interval": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "num_experts": 32,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2048,
                "ngram_vocab_size_base": 50000,
                "make_ngram_vocab_size_divisible_by": 512,
                "heads_per_ngram": 8,
                "ple_offload_to_host": offload_engram,
                "num_mtp_layers": 0,
            },
            "vision_config": {
                "depth": 6,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 2048,
                "num_position_embeddings": 2304,
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--use-hip", action="store_true")
    parser.add_argument("--out", default="logs/profile_breakdown.json")
    args = parser.parse_args()

    torch.manual_seed(0)
    cfg = _profile_cfg()
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.bfloat16)
    if args.use_hip:
        for mod in model.modules():
            if hasattr(mod, "use_fused_hip"):
                mod.use_fused_hip = True
    model.train()

    # Packed 2-doc multimodal sequence: doc 0 includes a 256x256 image (64 visual tokens)
    doc0 = torch.randint(10, 200000, (args.seq_len // 2,), device="cuda")
    doc0[4:68] = cfg.image_token_id
    doc1 = torch.randint(10, 200000, (args.seq_len - args.seq_len // 2,), device="cuda")
    packed = pack_documents_thd([doc0, doc1]).to("cuda")
    mm_types = torch.zeros_like(packed.input_ids, dtype=torch.int32)
    mm_types[0, 4:68] = 1
    pixel_values = torch.randn(256, 3 * 2 * 16 * 16, device="cuda", dtype=torch.bfloat16)
    grid_thw = torch.tensor([[1, 16, 16]], device="cuda", dtype=torch.long)

    def run_step():
        model.zero_grad(set_to_none=True)
        out = model(
            input_ids=packed.input_ids,
            position_ids=packed.position_ids,
            labels=packed.labels,
            pixel_values=pixel_values,
            image_grid_thw=grid_thw,
            mm_token_type_ids=mm_types,
            cu_seqlens=packed.cu_seqlens,
            seq_idx=packed.seq_idx,
            chunked_ce_chunk_size=1024,
        )
        out.loss.backward()

    # Warmup
    for _ in range(2):
        run_step()
    torch.cuda.synchronize()

    # Timed average
    t0 = time.perf_counter()
    for _ in range(3):
        run_step()
    torch.cuda.synchronize()
    avg_step_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        run_step()
        torch.cuda.synchronize()

    events = prof.key_averages()
    top_ops = []
    for ev in sorted(events, key=lambda e: e.device_time_total, reverse=True)[:35]:
        top_ops.append(
            {
                "name": ev.key,
                "calls": ev.count,
                "device_time_ms": ev.device_time_total / 1000.0,
                "self_device_time_ms": ev.self_device_time_total / 1000.0,
                "cpu_time_ms": ev.cpu_time_total / 1000.0,
            }
        )

    # Summarize time by architectural family
    buckets = {
        "linear_gemm_blas": 0.0,
        "elementwise_norm_sigmoid_silu": 0.0,
        "scatter_gather_index_copy": 0.0,
        "sdpa_attention": 0.0,
        "solve_triangular_gdn": 0.0,
        "conv1d_conv3d": 0.0,
        "topk_sort": 0.0,
        "other": 0.0,
    }
    total_self_dev_ms = sum(e.self_device_time_total for e in events) / 1000.0
    for e in events:
        ms = e.self_device_time_total / 1000.0
        k = e.key.lower()
        if any(x in k for x in ("gemm", "matmul", "mm", "addmm", "bmm", "blas", "ck_")):
            buckets["linear_gemm_blas"] += ms
        elif any(x in k for x in ("trsm", "triangular", "linalg_solve", "getrf")):
            buckets["solve_triangular_gdn"] += ms
        elif any(x in k for x in ("flash", "sdpa", "attention")):
            buckets["sdpa_attention"] += ms
        elif any(x in k for x in ("conv", "miopen")):
            buckets["conv1d_conv3d"] += ms
        elif any(x in k for x in ("scatter", "gather", "index", "copy", "cat", "fill")):
            buckets["scatter_gather_index_copy"] += ms
        elif any(x in k for x in ("topk", "sort", "searchsorted", "nonzero", "where")):
            buckets["topk_sort"] += ms
        elif any(x in k for x in ("elementwise", "reduce", "sigmoid", "silu", "pow", "rsqrt", "softmax", "mean", "sum", "mul", "add")):
            buckets["elementwise_norm_sigmoid_silu"] += ms
        else:
            buckets["other"] += ms

    report = {
        "seq_len": args.seq_len,
        "use_hip": args.use_hip,
        "avg_step_ms": avg_step_ms,
        "total_self_device_ms": total_self_dev_ms,
        "buckets_ms": buckets,
        "top_ops": top_ops,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"[profile] seq_len={args.seq_len} use_hip={args.use_hip} step={avg_step_ms:.1f} ms")
    for bname, bms in sorted(buckets.items(), key=lambda kv: -kv[1]):
        pct = 100.0 * bms / max(total_self_dev_ms, 1e-6)
        print(f"  {bname:32s}: {bms:8.2f} ms ({pct:5.1f}%)")


if __name__ == "__main__":
    main()
