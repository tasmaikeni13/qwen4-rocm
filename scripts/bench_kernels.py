"""Microbenchmark suite: Eager PyTorch vs torch.compile vs custom gfx942 HIP kernels.

Reports per-kernel latency (ms), speedup over eager PyTorch and torch.compile,
minimum required HBM traffic, achieved effective bandwidth (GB/s and % of
MI300X's 5.3 TB/s peak), and arithmetic intensity (FLOP/B) for roofline analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from qwen4_rocm.model.hyper_connection import (
    gated_residual_combine_reference,
    gated_residual_pre_reference,
)
from qwen4_rocm.ops.hip_loader import load_hip_kernels
from qwen4_rocm.ops.hyper_connection import (
    _FusedHCCombineFn,
    _FusedHCGateMixFn,
    _FusedHCGroupedRMSNormFn,
)
from qwen4_rocm.ops.qsa_ops import fused_qsa_indexer_scores
from qwen4_rocm.ops.quant_ops import (
    nvfp4_pack_kv,
    nvfp4_pack_kv_reference,
    nvfp4_unpack_kv,
    nvfp4_unpack_kv_reference,
)

MI300X_PEAK_HBM_GBPS = 5300.0
MI300X_PEAK_BF16_TFLOPS = 1300.0


def _bench_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    # Median trims occasional OS jitter cleanly
    return float(times[len(times) // 2])


def _record(name: str, bytes_moved: int, flops: float, eager_ms: float, compile_ms: float, hip_ms: float) -> dict:
    hip_gbps = (bytes_moved / 1e9) / (hip_ms / 1000.0)
    eager_gbps = (bytes_moved / 1e9) / (eager_ms / 1000.0)
    compile_gbps = (bytes_moved / 1e9) / (compile_ms / 1000.0)
    ai = flops / max(bytes_moved, 1)
    rec = {
        "kernel": name,
        "bytes_mb": bytes_moved / 1e6,
        "arithmetic_intensity_flop_per_byte": ai,
        "eager_ms": eager_ms,
        "compile_ms": compile_ms,
        "hip_ms": hip_ms,
        "speedup_vs_eager": eager_ms / hip_ms,
        "speedup_vs_compile": compile_ms / hip_ms,
        "eager_gbps": eager_gbps,
        "compile_gbps": compile_gbps,
        "hip_gbps": hip_gbps,
        "hip_pct_hbm_peak": 100.0 * hip_gbps / MI300X_PEAK_HBM_GBPS,
    }
    print(
        f"{name:34s} | eager={eager_ms:6.3f}ms | compile={compile_ms:6.3f}ms | hip={hip_ms:6.3f}ms "
        f"| vs_eager={rec['speedup_vs_eager']:5.2f}x | vs_compile={rec['speedup_vs_compile']:5.2f}x "
        f"| {hip_gbps:7.1f} GB/s ({rec['hip_pct_hbm_peak']:4.1f}%)"
    )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/kernel_benchmarks.json")
    args = parser.parse_args()

    hip = load_hip_kernels(verbose=True)
    assert hip is not None, "Custom HIP extension missing"
    results: list[dict] = []

    # 1. HC Grouped RMSNorm Fwd + Bwd (4 streams x 2048, 4096 tokens)
    bsz, seqlen, hc, hdim = 2, 2048, 4, 2048
    x = torch.randn(bsz, seqlen, hc * hdim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hc * hdim, device="cuda", dtype=torch.bfloat16)
    go = torch.randn_like(x)

    def hc_norm_fwd_ref(xt, wt):
        xf = xt.float().unflatten(-1, (hc, hdim))
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return ((xf * inv).flatten(-2) * (1.0 + wt.float())).to(xt.dtype), inv.squeeze(-1)

    def hc_norm_bwd_ref(got, xt, wt, inv):
        xf = xt.float().unflatten(-1, (hc, hdim))
        gf = got.float().unflatten(-1, (hc, hdim))
        wf = (1.0 + wt.float()).view(hc, hdim)
        xh = xf * inv.unsqueeze(-1)
        gw = (gf * xh).reshape(-1, hc * hdim).sum(dim=0).to(wt.dtype)
        dm = ((gf * wf) * xh).mean(dim=-1, keepdim=True)
        gx = (inv.unsqueeze(-1) * (gf * wf - xh * dm)).flatten(-2).to(xt.dtype)
        return gx, gw

    hc_norm_fwd_c = torch.compile(hc_norm_fwd_ref)
    hc_norm_bwd_c = torch.compile(hc_norm_bwd_ref)
    inv_dummy = torch.ones(bsz, seqlen, hc, device="cuda", dtype=torch.float32)

    # Algorithmic HBM bytes: fwd reads x,w writes out + inv; bwd reads go,x,w,inv writes gx,gw
    bytes_hcnorm = (bsz * seqlen * hc * hdim * 2) * 5 + (hc * hdim * 2) * 3
    flops_hcnorm = float(bsz * seqlen * hc * hdim * 12)
    def hc_norm_eager():
        o, iv = hc_norm_fwd_ref(x, w)
        return o, *hc_norm_bwd_ref(go, x, w, iv)
    def hc_norm_comp():
        o, iv = hc_norm_fwd_c(x, w)
        return o, *hc_norm_bwd_c(go, x, w, iv)
    def hc_norm_hip():
        out, inv = hip.hc_grouped_rmsnorm_fwd(x, w, hc, hdim, 1e-6)
        gx, gw = hip.hc_grouped_rmsnorm_bwd(go, x, w, inv, hc, hdim)
        return out, gx, gw
    results.append(_record("hc_grouped_rmsnorm_fwd+bwd", bytes_hcnorm, flops_hcnorm, _bench_ms(hc_norm_eager), _bench_ms(hc_norm_comp), _bench_ms(hc_norm_hip)))

    # 2. HC Gate Mix Fwd + Bwd (compile Fwd & Bwd separately matching autograd steps)
    gate_logits = torch.randn_like(x)
    go_mix = torch.randn(bsz, seqlen, hdim, device="cuda", dtype=torch.bfloat16)

    def hc_mix_fwd_ref(xn, gl):
        return (torch.sigmoid(gl).unflatten(-1, (hc, hdim)) * xn.unflatten(-1, (hc, hdim))).mean(dim=-2)

    def hc_mix_bwd_ref(gom, xn, gl):
        sig = torch.sigmoid(gl.float()).unflatten(-1, (hc, hdim))
        xvf = xn.float().unflatten(-1, (hc, hdim))
        gf = gom.float().unsqueeze(-2) / hc
        return (gf * sig).flatten(-2).to(xn.dtype), (gf * xvf * sig * (1.0 - sig)).flatten(-2).to(gl.dtype)

    hc_mix_fwd_c = torch.compile(hc_mix_fwd_ref)
    hc_mix_bwd_c = torch.compile(hc_mix_bwd_ref)
    bytes_hcmix = (bsz * seqlen * hc * hdim * 2) * 6 + (bsz * seqlen * hdim * 2) * 2
    flops_hcmix = float(bsz * seqlen * hc * hdim * 10)
    def hc_mix_eager():
        return hc_mix_fwd_ref(x, gate_logits), *hc_mix_bwd_ref(go_mix, x, gate_logits)
    def hc_mix_comp():
        return hc_mix_fwd_c(x, gate_logits), *hc_mix_bwd_c(go_mix, x, gate_logits)
    def hc_mix_hip():
        out = hip.hc_gate_mix_fwd(x, gate_logits, hc, hdim)
        gx, gg = hip.hc_gate_mix_bwd(go_mix, x, gate_logits, hc, hdim)
        return out, gx, gg
    results.append(_record("hc_gate_mix_fwd+bwd", bytes_hcmix, flops_hcmix, _bench_ms(hc_mix_eager), _bench_ms(hc_mix_comp), _bench_ms(hc_mix_hip)))

    # 3. HC Combine Fwd + Bwd (separate Fwd & Bwd matching autograd steps)
    inj = torch.randn(bsz, seqlen, hc, device="cuda", dtype=torch.bfloat16)
    blk = torch.randn(bsz, seqlen, hdim, device="cuda", dtype=torch.bfloat16)

    def hc_comb_fwd_ref(hi, b, iw):
        return gated_residual_combine_reference(hi, b, iw)

    def hc_comb_bwd_ref(got, b, iw):
        gv = got.unflatten(-1, (hc, hdim))
        return (gv * iw.unsqueeze(-1)).sum(dim=-2), (gv * b.unsqueeze(-2)).sum(dim=-1)

    hc_comb_fwd_c = torch.compile(hc_comb_fwd_ref)
    hc_comb_bwd_c = torch.compile(hc_comb_bwd_ref)
    bytes_hccomb = (bsz * seqlen * hc * hdim * 2) * 3 + (bsz * seqlen * hdim * 2) * 3
    flops_hccomb = float(bsz * seqlen * hc * hdim * 6)
    def hc_comb_eager():
        return hc_comb_fwd_ref(x, blk, inj), *hc_comb_bwd_ref(go, blk, inj)
    def hc_comb_comp():
        return hc_comb_fwd_c(x, blk, inj), *hc_comb_bwd_c(go, blk, inj)
    def hc_comb_hip():
        out = hip.hc_combine_fwd(x, blk, inj)
        gb, gi = hip.hc_combine_bwd(go, blk, inj)
        return out, gb, gi
    results.append(_record("hc_combine_fwd+bwd", bytes_hccomb, flops_hccomb, _bench_ms(hc_comb_eager), _bench_ms(hc_comb_comp), _bench_ms(hc_comb_hip)))

    # 4. 248K-Vocab Softmax Cross-Entropy Fwd + Inplace Grad (1024 x 248320 BF16)
    ce_rows, ce_vocab = 1024, 248320
    logits = torch.randn(ce_rows, ce_vocab, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, ce_vocab, (ce_rows,), device="cuda", dtype=torch.long)

    def ce_ref(lg, tgt):
        loss = F.cross_entropy(lg.float(), tgt, reduction="sum")
        probs = F.softmax(lg.float(), dim=-1)
        probs[torch.arange(ce_rows, device=lg.device), tgt] -= 1.0
        probs.mul_(1.0 / ce_rows)
        return loss, probs.to(torch.bfloat16)

    ce_compiled = torch.compile(ce_ref)
    # Algorithmic HBM bytes: fwd read logits + bwd read+write inplace BF16 logits
    bytes_ce = ce_rows * ce_vocab * 2 * 3
    flops_ce = float(ce_rows * ce_vocab * 8)
    t_e = _bench_ms(lambda: ce_ref(logits, targets), warmup=4, iters=15)
    t_c = _bench_ms(lambda: ce_compiled(logits, targets), warmup=4, iters=15)
    def ce_hip():
        loss = hip.softmax_ce_fwd(logits, targets).sum()
        g = hip.softmax_ce_grad_inplace(logits, targets, 1.0 / ce_rows)
        return loss, g
    t_h = _bench_ms(ce_hip, warmup=4, iters=15)
    results.append(_record("softmax_ce_248k_fwd+bwd", bytes_ce, flops_ce, t_e, t_c, t_h))

    # 5. QSA Indexer ReLU-Sum Fwd + Bwd (1 x 4096 x 4 x 128 vs 1024 blocks)
    qb, qt, qh, qd, qn = 1, 4096, 4, 128, 1024
    qq = torch.randn(qb, qt, qh, qd, device="cuda", dtype=torch.bfloat16)
    kk = torch.randn(qb, qn, qd, device="cuda", dtype=torch.bfloat16)
    gs = torch.randn(qb, qt, qn, device="cuda", dtype=torch.float32)
    qscale = qd**-0.5

    def qsa_ref(q_t, k_t, g_t):
        raw = torch.matmul(q_t.float(), k_t.transpose(-1, -2).float().unsqueeze(1))
        scores = raw.relu().sum(dim=-2) * qscale
        g_raw = (g_t.unsqueeze(-2) * qscale) * (raw > 0)
        gq = torch.matmul(g_raw, k_t.float().unsqueeze(1)).to(q_t.dtype)
        gk = torch.einsum("bthn,bthd->bnd", g_raw, q_t.float()).to(k_t.dtype)
        return scores, gq, gk

    qsa_compiled = torch.compile(qsa_ref)
    bytes_qsa = (qb * qt * qh * qd * 2) * 3 + (qb * qn * qd * 2) * 3 + (qb * qt * qn * 4) * 2
    flops_qsa = float(2 * qb * qt * qh * qn * qd * 3)
    t_e = _bench_ms(lambda: qsa_ref(qq, kk, gs), warmup=4, iters=15)
    t_c = _bench_ms(lambda: qsa_compiled(qq, kk, gs), warmup=4, iters=15)
    def qsa_hip():
        sc = hip.qsa_indexer_scores_fwd(qq, kk, qscale)
        gq, gk = hip.qsa_indexer_scores_bwd(gs, qq, kk, qscale)
        return sc, gq, gk
    t_h = _bench_ms(qsa_hip, warmup=4, iters=15)
    results.append(_record("qsa_indexer_4k_fwd+bwd", bytes_qsa, flops_qsa, t_e, t_c, t_h))

    # 5b. QSA Indexer 16K scaling check (1 x 16384 x 4 x 128 vs 4096 blocks)
    qt16, qn16 = 16384, 4096
    qq16 = torch.randn(qb, qt16, qh, qd, device="cuda", dtype=torch.bfloat16)
    kk16 = torch.randn(qb, qn16, qd, device="cuda", dtype=torch.bfloat16)
    gs16 = torch.randn(qb, qt16, qn16, device="cuda", dtype=torch.float32)
    bytes_qsa16 = (qb * qt16 * qh * qd * 2) * 3 + (qb * qn16 * qd * 2) * 3 + (qb * qt16 * qn16 * 4) * 2
    flops_qsa16 = float(2 * qb * qt16 * qh * qn16 * qd * 3)
    t_e16 = _bench_ms(lambda: qsa_ref(qq16, kk16, gs16), warmup=3, iters=10)
    t_c16 = _bench_ms(lambda: qsa_compiled(qq16, kk16, gs16), warmup=3, iters=10)
    def qsa_hip16():
        sc = hip.qsa_indexer_scores_fwd(qq16, kk16, qscale)
        gq, gk = hip.qsa_indexer_scores_bwd(gs16, qq16, kk16, qscale)
        return sc, gq, gk
    t_h16 = _bench_ms(qsa_hip16, warmup=3, iters=10)
    results.append(_record("qsa_indexer_16k_fwd+bwd", bytes_qsa16, flops_qsa16, t_e16, t_c16, t_h16))
    del qq16, kk16, gs16
    torch.cuda.empty_cache()

    # 6. NVFP4 Block-16 KV Pack + Unpack (10 layers * 2 * 4096 * 256 BF16)
    kv_bf16 = torch.randn(10, 2, 4096, 256, device="cuda", dtype=torch.bfloat16)
    def nvfp4_ref(t):
        p = nvfp4_pack_kv_reference(t)
        return nvfp4_unpack_kv_reference(p, 256, torch.bfloat16)
    nvfp4_compiled = torch.compile(nvfp4_ref)
    def nvfp4_hip():
        p = hip.nvfp4_pack_kv(kv_bf16)
        return hip.nvfp4_unpack_kv(p, 256)
    bytes_nv = kv_bf16.numel() * 2 * 2 + (kv_bf16.numel() // 16) * 9 * 2
    flops_nv = float(kv_bf16.numel() * 14)
    t_e = _bench_ms(lambda: nvfp4_ref(kv_bf16))
    t_c = _bench_ms(lambda: nvfp4_compiled(kv_bf16))
    t_h = _bench_ms(nvfp4_hip)
    results.append(_record("nvfp4_kv_pack+unpack", bytes_nv, flops_nv, t_e, t_c, t_h))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
