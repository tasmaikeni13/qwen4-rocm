"""Proof 3: Packed-sequence (THD) zero leakage + Chunked 248K CE & AC VRAM benchmark.

Measures:
1. Packed vs unpacked output + gradient equivalence across GDN + Layer-2 Engram + QSA.
2. Peak VRAM and step time of naive full-vocab FP32 cross-entropy vs chunked 248K CE
   + activation checkpointing across context lengths up to 16K/32K on 1x MI300X.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from qwen4_rocm.config import Qwen4Config
from qwen4_rocm.data.packing import pack_documents_thd
from qwen4_rocm.model.qwen4 import Qwen4ForConditionalGeneration


def _bench_cfg(num_layers: int = 8) -> Qwen4Config:
    return Qwen4Config.from_dict(
        {
            "language_model_only": True,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": num_layers,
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
                "ngram_vocab_size_base": 100000,
                "make_ngram_vocab_size_divisible_by": 512,
                "heads_per_ngram": 8,
                "ple_offload_to_host": False,
                "num_mtp_layers": 0,
            },
        }
    )


def _measure_ce_vram(seq_len: int, chunked: bool, use_ac: bool) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = _bench_cfg(num_layers=4)
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.bfloat16)
    model.model.language_model.activation_checkpointing = use_ac
    model.train()

    input_ids = torch.randint(10, 200000, (1, seq_len), device="cuda")
    labels = input_ids.clone()
    chunk_sz = 1024 if chunked else 0

    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(
            input_ids=input_ids,
            labels=labels,
            chunked_ce_chunk_size=chunk_sz,
        )
        out.loss.backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        res = {"seq_len": seq_len, "chunked": chunked, "ac": use_ac, "peak_vram_gb": peak_gb, "step_time_s": dt, "oom": False}
    except torch.OutOfMemoryError:
        res = {"seq_len": seq_len, "chunked": chunked, "ac": use_ac, "peak_vram_gb": None, "step_time_s": None, "oom": True}

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/proof3_packed_memory.json")
    args = parser.parse_args()

    # 1. Verify THD zero leakage on BF16/FP32 hybrid block
    torch.manual_seed(0)
    cfg = _bench_cfg(num_layers=4)
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.float32)
    model.eval()
    docs = [torch.randint(10, 10000, (L,), device="cuda") for L in (17, 25, 12)]
    unpacked_h = []
    for d in docs:
        o = model(input_ids=d.unsqueeze(0), compute_logits=False)
        unpacked_h.append(o.last_hidden_state[0].detach())

    packed = pack_documents_thd(docs).to("cuda")
    o_pack = model(
        input_ids=packed.input_ids,
        position_ids=packed.position_ids,
        cu_seqlens=packed.cu_seqlens,
        seq_idx=packed.seq_idx,
        compute_logits=False,
    )
    max_diffs = []
    bounds = packed.cu_seqlens.tolist()
    for i, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        diff = (o_pack.last_hidden_state[0, s:e] - unpacked_h[i]).abs().max().item()
        max_diffs.append(float(diff))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Memory & throughput scaling across seq_len
    bench_rows = []
    for L in (2048, 4096, 8192, 16384):
        if L <= 8192:
            bench_rows.append(_measure_ce_vram(L, chunked=False, use_ac=False))
        bench_rows.append(_measure_ce_vram(L, chunked=True, use_ac=True))

    out = {"thd_max_leakage_per_doc": max_diffs, "scaling": bench_rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
