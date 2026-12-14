"""Proof 5: Stateful decode throughput, NVFP4 KV memory savings, and MTP speculative speedup."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from qwen4_rocm.data.multimodal import Qwen4ProcessorWrapper
from qwen4_rocm.engine.generate import Qwen4Generator
from qwen4_rocm.model.weights import load_qwen4_weights, resolve_snapshot_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--out", default="logs/proof5_decode_mtp.json")
    parser.add_argument("--use-hip", action="store_true")
    args = parser.parse_args()

    snap = resolve_snapshot_dir(args.model)
    proc = Qwen4ProcessorWrapper(snap)
    model = load_qwen4_weights(
        snap,
        device="cuda",
        dtype=torch.bfloat16,
        offload_engram_to_host=True,
        load_mtp=True,
        load_vision=False,
    )
    if args.use_hip:
        for mod in model.modules():
            if hasattr(mod, "use_fused_hip"):
                mod.use_fused_hip = True

    gen = Qwen4Generator(model, proc)
    prompt = "Explain why Gated DeltaNet + Sparse Attention reduces KV cache footprint on long sequences."
    batch = proc.prepare_inputs(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        reasoning_effort="off",
        device="cuda",
    )

    # Warmup
    _ = gen.generate(batch["input_ids"], max_new_tokens=8, temperature=0.0, kv_dtype="bf16", use_mtp=False)

    res_bf16 = gen.generate(
        batch["input_ids"], max_new_tokens=args.max_new_tokens, temperature=0.0, kv_dtype="bf16", use_mtp=False
    )
    res_nvfp4 = gen.generate(
        batch["input_ids"], max_new_tokens=args.max_new_tokens, temperature=0.0, kv_dtype="nvfp4", use_mtp=False
    )
    res_mtp = gen.generate(
        batch["input_ids"],
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        kv_dtype="bf16",
        use_mtp=True,
        num_draft_steps=3,
    )

    # Measure pure QSA KV cache memory ratio at 4096-token simulated context
    from qwen4_rocm.ops.quant_ops import nvfp4_pack_kv

    dummy_kv = torch.randn(1, 2, 4096, 256, device="cuda", dtype=torch.bfloat16)
    packed_kv = nvfp4_pack_kv(dummy_kv)
    bf16_kv_bytes_10l = 10 * 2 * dummy_kv.numel() * dummy_kv.element_size()
    nvfp4_kv_bytes_10l = 10 * 2 * packed_kv.numel() * packed_kv.element_size()

    exact_mtp_match = torch.equal(res_bf16.output_ids, res_mtp.output_ids)
    out = {
        "bf16": res_bf16.stats.__dict__ | {"text": res_bf16.text},
        "nvfp4": res_nvfp4.stats.__dict__ | {"text": res_nvfp4.text},
        "mtp": res_mtp.stats.__dict__ | {"text": res_mtp.text},
        "mtp_exact_greedy_match": exact_mtp_match,
        "kv_4k_10layers_bf16_mb": bf16_kv_bytes_10l / 1e6,
        "kv_4k_10layers_nvfp4_mb": nvfp4_kv_bytes_10l / 1e6,
        "kv_compression_ratio": bf16_kv_bytes_10l / nvfp4_kv_bytes_10l,
        "mtp_speedup_vs_bf16": res_mtp.stats.tokens_per_sec / max(res_bf16.stats.tokens_per_sec, 1e-6),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
