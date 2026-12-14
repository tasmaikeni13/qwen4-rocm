"""Scratch proxy pretraining on streaming FineWeb-Edu (GDN + QSA + HC + Engram + MTP).

Demonstrates full pretraining dynamics of a configurable scaled-down Qwen4 variant
on 1x MI300X, logging:
- Main cross-entropy loss, MoE auxiliary load-balancing loss, and MTP auxiliary loss
- Gradient L2 norms
- MoE expert routing entropy / utilization balance
- Hyper-Connection stream mixing weights across layers
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from ..config import Qwen4Config
from ..model.qwen4 import Qwen4ForConditionalGeneration


def _streaming_token_batches(
    tokenizer_path: str,
    seq_len: int,
    batch_size: int,
    num_steps: int,
) -> list[torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    eos = tok.eos_token_id or 248044
    buf: list[int] = []
    batches: list[torch.Tensor] = []
    needed = batch_size * num_steps

    for ex in ds:
        ids = tok.encode(ex["text"])
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= (seq_len + 1):
            chunk = buf[: seq_len + 1]
            buf = buf[seq_len + 1 :]
            batches.append(torch.tensor(chunk, dtype=torch.long))
            if len(batches) >= needed:
                del ds
                return batches
    del ds
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain a scaled Qwen4 proxy from scratch on FineWeb-Edu.")
    parser.add_argument("--config", default="configs/proxy_tiny_pretrain.json")
    parser.add_argument("--tokenizer", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--out-dir", default="logs/proxy_pretrain")
    parser.add_argument("--use-hip", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)

    cfg = Qwen4Config.from_pretrained(args.config)
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.bfloat16)
    if args.use_hip:
        for mod in model.modules():
            if hasattr(mod, "use_fused_hip"):
                mod.use_fused_hip = True

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pretrain] model params: {n_params / 1e6:.2f}M, preparing {args.steps} FineWeb-Edu batches...")
    samples = _streaming_token_batches(args.tokenizer, args.seq_len, args.batch_size, args.steps)

    # AdamW with higher LR for GPU-resident Engram table (no weight decay on embeddings)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or "embed" in name or "ngram" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    history: list[dict] = []
    model.train()
    t0 = time.perf_counter()

    for step in range(args.steps):
        batch = torch.stack(samples[step * args.batch_size : (step + 1) * args.batch_size]).to("cuda")
        input_ids = batch[:, :-1]
        labels = batch[:, 1:]

        # Cosine LR decay with 10-step linear warmup
        if step < 10:
            lr_mult = (step + 1) / 10.0
        else:
            prog = (step - 10) / max(1, args.steps - 10)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        out = model(
            input_ids=input_ids,
            labels=labels,
            chunked_ce_chunk_size=1024,
            compute_mtp_loss=True,
        )
        out.loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        # Measure MoE expert routing entropy & Hyper-Connection injection spread
        with torch.no_grad():
            r_probs = torch.softmax(out.router_logits[0].float(), dim=-1)
            _, top_idx = torch.topk(r_probs, cfg.text_config.num_experts_per_tok, dim=-1)
            counts = torch.bincount(top_idx.reshape(-1), minlength=cfg.text_config.num_experts).float()
            frac = counts / counts.sum().clamp_min(1.0)
            active_experts = int((counts > 0).sum().item())
            p_nz = frac[frac > 0]
            router_entropy = float(-(p_nz * p_nz.log()).sum().item() / math.log(cfg.text_config.num_experts))

            hc_inj_std = float(
                model.model.language_model.layers[0].attn_hyper_connection.block_inject_weight.weight.std().item()
            )

        rec = {
            "step": step + 1,
            "total_loss": float(out.loss.item()),
            "ce_loss": float(out.ce_loss.item()),
            "aux_loss": float(out.aux_loss.item()),
            "mtp_loss": float(out.mtp_loss.item()) if out.mtp_loss is not None else 0.0,
            "grad_norm": grad_norm,
            "router_entropy_norm": router_entropy,
            "active_experts_l0": active_experts,
            "hc_inject_std_l0": hc_inj_std,
            "lr": opt.param_groups[0]["lr"],
            "elapsed_s": time.perf_counter() - t0,
        }
        history.append(rec)
        if (step + 1) % 10 == 0 or step == 0:
            print(
                f"step {step+1:3d}/{args.steps} | ce={rec['ce_loss']:.3f} | mtp={rec['mtp_loss']:.3f} "
                f"| aux={rec['aux_loss']:.3f} | gnorm={grad_norm:.2f} | exp_ent={router_entropy:.3f} ({active_experts}/{cfg.text_config.num_experts})"
            )

    (out_dir / "metrics.json").write_text(json.dumps(history, indent=2))
    print(f"[pretrain] finished in {time.perf_counter() - t0:.1f}s -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
