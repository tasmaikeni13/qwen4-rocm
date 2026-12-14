"""Generate plots from verified MI300X logs into assets/plots/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D0D7DE",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#EAECEF",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.fontsize": 9,
        }
    )


def plot_pretrain(log_path: Path, out_path: Path) -> None:
    data = json.loads(log_path.read_text())
    steps = [r["step"] for r in data]
    ce = [r["ce_loss"] for r in data]
    mtp = [r["mtp_loss"] for r in data]
    ent = [r["router_entropy_norm"] for r in data]
    gnorm = [r["grad_norm"] for r in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)

    ax1.plot(steps, ce, color="#1F4E79", lw=2.0, label=f"CE loss ({ce[0]:.2f} \u2192 {ce[-1]:.2f})")
    ax1.plot(steps, mtp, color="#D97706", lw=1.8, linestyle="--", label=f"MTP loss ({mtp[0]:.2f} \u2192 {mtp[-1]:.2f})")
    ax1.set_title("FineWeb Edu 356.8M Proxy Pretraining (MI300X)")
    ax1.set_xlabel("Optimizer Step (batch=4, seq_len=512)")
    ax1.set_ylabel("Loss (nats)")
    ax1.legend(loc="center right")

    ax2.plot(steps, ent, color="#0F766E", lw=2.0, label="Normalized MoE Entropy (16/16 experts)")
    ax2.set_ylim(0.85, 1.02)
    ax2.set_title("MoE Load Balance & Gradient Stability")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Normalized Router Entropy", color="#0F766E")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(steps, gnorm, color="#9CA3AF", lw=1.2, alpha=0.85, label="Grad Norm (clipped @ 1.0)")
    ax2_r.set_ylabel("Global Grad Norm", color="#4B5563")
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_medpix_lora(log_path: Path, out_path: Path) -> None:
    payload = json.loads(log_path.read_text())
    hist = payload["history"]
    steps = [r["step"] for r in hist]
    ce = [r["ce_loss"] for r in hist]
    gnorm = [r["grad_norm"] for r in hist]
    vram = [r["peak_vram_gb"] for r in hist]

    win = 5
    smooth = [np.mean(ce[max(0, i - win + 1) : i + 1]) for i in range(len(ce))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)

    ax1.plot(steps, ce, color="#93C5FD", lw=1.3, label="Raw step CE loss")
    ax1.plot(steps, smooth, color="#1D4ED8", lw=2.3, label="5 step moving avg")
    ax1.set_title("Qwen4 35B A3B MedPix VQA LoRA (5.78M / 35.49B)")
    ax1.set_xlabel("Optimizer Step (grad_accum=4)")
    ax1.set_ylabel("Assistant Span CE Loss")
    ax1.legend(loc="center right")

    ax2.plot(steps, vram, color="#059669", lw=2.2, label=f"Peak VRAM (max {max(vram):.1f} / 192 GB)")
    ax2.set_ylim(0, 100)
    ax2.set_title("Single MI300X Footprint & LoRA Grad Norms")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Peak HBM3 Allocated (GB)", color="#059669")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(steps, gnorm, color="#B45309", lw=1.3, alpha=0.8, label="LoRA Grad Norm")
    ax2_r.set_ylabel("Grad Norm", color="#B45309")
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_kernels_and_roofline(log_path: Path, out_path: Path) -> None:
    rows = json.loads(log_path.read_text())
    labels = [
        r["kernel"]
        .replace("_fwd+bwd", "")
        .replace("_pack+unpack", "")
        .replace("hc_grouped_rmsnorm", "HC RMSNorm")
        .replace("hc_gate_mix", "HC Gate Mix")
        .replace("hc_combine", "HC Combine")
        .replace("softmax_ce_248k", "248K CE")
        .replace("qsa_indexer_4k", "QSA Idx 4K")
        .replace("qsa_indexer_16k", "QSA Idx 16K")
        .replace("nvfp4_kv", "NVFP4 KV")
        for r in rows
    ]
    vs_eager = [r["speedup_vs_eager"] for r in rows]
    vs_compile = [r["speedup_vs_compile"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), constrained_layout=True)

    y = np.arange(len(labels))
    h = 0.36
    bars_c = ax1.barh(y - h / 2, vs_compile, height=h, color="#0F766E", label="Speedup vs torch.compile")
    bars_e = ax1.barh(y + h / 2, vs_eager, height=h, color="#1F4E79", alpha=0.85, label="Speedup vs Eager PyTorch")
    ax1.axvline(1.0, color="#DC2626", lw=1.1, linestyle=":", label="Parity (1.0x)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.7, 55.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup (log scale, higher is better)")
    ax1.set_title("Custom gfx942 HIP Kernels vs PyTorch & torch.compile")
    ax1.legend(loc="center right")

    for b in bars_c:
        val = b.get_width()
        ax1.text(val * 1.06, b.get_y() + b.get_height() / 2, f"{val:.2f}x", va="center", fontsize=8, color="#0F766E", fontweight="bold")
    for b in bars_e:
        val = b.get_width()
        ax1.text(val * 1.06, b.get_y() + b.get_height() / 2, f"{val:.2f}x", va="center", fontsize=8, color="#1F4E79")

    # Roofline: MI300X HBM3 = 5.3 TB/s, BF16 MFMA peak = 1300 TFLOP/s
    ai_grid = np.logspace(-0.4, 3.0, 200)
    mem_roof = (5300.0 * ai_grid) / 1000.0  # TFLOP/s
    comp_roof = np.full_like(ai_grid, 1300.0)
    roof = np.minimum(mem_roof, comp_roof)
    ax2.loglog(ai_grid, roof, color="#111827", lw=2.2, label="MI300X Peak Roofline (5.3 TB/s, 1300 TF)")

    # Distinct non overlapping annotation offsets (points) for all 7 roofline kernels
    offsets = [
        (28, -14),   # HC RMSNorm
        (-15, -32),  # HC Gate Mix
        (-74, 14),   # HC Combine
        (14, -28),   # 248K CE
        (-68, -28),  # QSA Idx 4K
        (-75, 16),   # QSA Idx 16K
        (22, 18),    # NVFP4 KV
    ]
    colors = ["#2563EB", "#0891B2", "#0D9488", "#D97706", "#7C3AED", "#9333EA", "#DC2626"]
    for idx, r in enumerate(rows):
        ai = r["arithmetic_intensity_flop_per_byte"]
        achieved_tflops = (r["hip_gbps"] * ai) / 1000.0
        ax2.scatter(ai, achieved_tflops, color=colors[idx % len(colors)], s=65, zorder=5, edgecolor="#FFFFFF", linewidth=0.8)
        label_txt = (
            f"{labels[idx]}\n({r['hip_pct_hbm_peak']:.1f}% HBM)"
            if ai < 10
            else f"{labels[idx]}\n({achieved_tflops:.1f} TF)"
        )
        dx, dy = offsets[idx]
        ax2.annotate(
            label_txt,
            xy=(ai, achieved_tflops),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            color="#1F2937",
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
        )

    ax2.set_xlim(0.32, 900)
    ax2.set_ylim(0.5, 2200)
    ax2.set_xlabel("Arithmetic Intensity (FLOP / Byte)")
    ax2.set_ylabel("Achieved Throughput (TFLOP/s)")
    ax2.set_title("MI300X Roofline Placement (gfx942 HIP)")
    ax2.legend(loc="upper left")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_memory_and_decode(mem_path: Path, dec_path: Path, prof_base: Path, prof_hip: Path, out_path: Path) -> None:
    mem = json.loads(mem_path.read_text())["scaling"]
    dec = json.loads(dec_path.read_text())
    pb = json.loads(prof_base.read_text())
    ph = json.loads(prof_hip.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)

    seq_lens = [2048, 4096, 8192, 16384]
    std_vram = []
    for L in seq_lens:
        hit = [r["peak_vram_gb"] for r in mem if r["seq_len"] == L and not r["chunked"]]
        std_vram.append(hit[0] if hit else np.nan)
    chk_vram = [next(r["peak_vram_gb"] for r in mem if r["seq_len"] == L and r["chunked"]) for L in seq_lens]

    x = np.arange(len(seq_lens))
    w = 0.35
    b1 = ax1.bar(x - w / 2, [0 if np.isnan(v) else v for v in std_vram], width=w, color="#94A3B8", label="Standard 248K CE (no AC)")
    b2 = ax1.bar(x + w / 2, chk_vram, width=w, color="#0F766E", label="Chunked 248K CE + AC")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(s) for s in seq_lens])
    ax1.set_xlabel("Sequence Length (tokens)")
    ax1.set_ylabel("Peak HBM3 VRAM (GB)")
    ax1.set_ylim(0, 74)
    ax1.set_title("248K Vocab Training Peak VRAM Scaling")
    ax1.legend(loc="upper left")

    for i, bar in enumerate(b1):
        val = std_vram[i]
        if not np.isnan(val):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}G", ha="center", fontsize=8, color="#475569")
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2, 2.0, "Not run", ha="center", fontsize=7.5, color="#64748B")
    for bar in b2:
        val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}G", ha="center", fontsize=8, color="#0F766E", fontweight="bold")

    modes = ["BF16\nDecode", "NVFP4 KV\n(3.56x KV cap)", "MTP k=3\n(55.8% accept)"]
    toks = [dec["bf16"]["tokens_per_sec"], dec["nvfp4"]["tokens_per_sec"], dec["mtp"]["tokens_per_sec"]]
    bars = ax2.bar(modes, toks, width=0.48, color=["#1F4E79", "#0891B2", "#D97706"])
    ax2.set_ylim(0, 14.5)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title(
        f"35B Stateful Decode & Step GPU Self Time\n"
        f"(HIP step GPU self time: {pb['total_self_device_ms']:.0f}ms \u2192 {ph['total_self_device_ms']:.0f}ms)"
    )
    for idx, bar in enumerate(bars):
        val = bar.get_height()
        tag = f"{val:.2f} tok/s"
        if idx == 2:
            tag += f"\n({dec['mtp_speedup_vs_bf16']:.2f}x)"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.3, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    logs = root / "logs"
    plots = root / "assets" / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    plot_pretrain(logs / "proxy_pretrain" / "metrics.json", plots / "pretrain_proxy_convergence.png")
    plot_medpix_lora(logs / "medpix_lora" / "metrics.json", plots / "medpix_lora_vlm.png")
    plot_kernels_and_roofline(logs / "kernel_benchmarks.json", plots / "kernel_benchmarks_roofline.png")
    plot_memory_and_decode(
        logs / "proof3_packed_memory.json",
        logs / "proof5_decode_mtp.json",
        logs / "profile_baseline.json",
        logs / "profile_hip.json",
        plots / "memory_and_decode_scaling.png",
    )
    print(f"[plots] wrote 4 figures to {plots}")


if __name__ == "__main__":
    main()
