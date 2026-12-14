"""Multimodal LoRA fine-tuning of the real Qwen4-35B-A3B checkpoint on 1x MI300X.

Runs directly on the 56B (35B decoder + 20.5B host-offloaded Engram + 0.45B vision)
checkpoint using MedPix-VQA, activation checkpointing, chunked 248K-vocab cross-entropy,
and custom gfx942 HIP kernels. Records peak VRAM, step latency, loss trajectory, and
before/after visual question-answering samples.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset

from ..data.multimodal import Qwen4ProcessorWrapper
from ..engine.generate import Qwen4Generator
from ..model.weights import load_qwen4_weights
from .lora import apply_lora, lora_state_dict


def _evaluate_sample(gen: Qwen4Generator, proc: Qwen4ProcessorWrapper, sample: dict) -> str:
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample["image_id"]},
                {"type": "text", "text": sample["question"].strip()},
            ],
        }
    ]
    batch = proc.prepare_inputs(msgs, add_generation_prompt=True, reasoning_effort="off", device="cuda")
    res = gen.generate(
        input_ids=batch["input_ids"],
        attention_mask=batch.get("attention_mask"),
        pixel_values=batch.get("pixel_values"),
        image_grid_thw=batch.get("image_grid_thw"),
        mm_token_type_ids=batch.get("mm_token_type_ids"),
        max_new_tokens=48,
        temperature=0.0,
    )
    return res.text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen4-35B-A3B on MedPix-VQA on 1x MI300X.")
    parser.add_argument("--config", default="configs/lora_medpix_mi300x.json")
    parser.add_argument("--out-dir", default="logs/medpix_lora")
    parser.add_argument("--use-hip", action="store_true")
    args = parser.parse_args()

    cfg_d = json.loads(Path(args.config).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg_d.get("seed", 1234))

    proc = Qwen4ProcessorWrapper(
        cfg_d["model_id"],
        shortest_edge=cfg_d["shortest_edge"],
        longest_edge=cfg_d["longest_edge"],
    )
    model = load_qwen4_weights(
        cfg_d["model_id"],
        device="cuda",
        dtype=torch.bfloat16,
        offload_engram_to_host=True,
        load_mtp=False,
        load_vision=True,
    )

    if args.use_hip:
        for mod in model.modules():
            if hasattr(mod, "use_fused_hip"):
                mod.use_fused_hip = True

    model.model.language_model.activation_checkpointing = cfg_d.get("activation_checkpointing", True)
    wrapped = apply_lora(
        model,
        cfg_d["lora_targets"],
        rank=cfg_d["lora_rank"],
        alpha=cfg_d["lora_alpha"],
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[lora] wrapped {len(wrapped)} projections; trainable={trainable/1e6:.2f}M / {total/1e9:.2f}B GPU params")

    # Load MedPix-VQA train and validation splits cleanly
    ds_train = load_dataset(cfg_d["dataset"], split="train")
    ds_val = load_dataset(cfg_d["dataset"], split="validation")

    val_examples = [ds_val[i] for i in range(min(3, len(ds_val)))]
    gen = Qwen4Generator(model, proc)
    before_outputs = []
    model.eval()
    for i, ex in enumerate(val_examples):
        pred = _evaluate_sample(gen, proc, ex)
        before_outputs.append({"question": ex["question"], "target": ex["answer"], "before": pred})
        print(f"[before val {i}] Q: {ex['question'].strip()}\n  target: {ex['answer'].strip()}\n  pred  : {pred}")

    # Build tokenized VQA training stream
    train_batches: list[dict[str, torch.Tensor]] = []
    max_samples = cfg_d["max_steps"] * cfg_d["grad_accum_steps"]
    for idx in range(len(ds_train)):
        ex = ds_train[idx]
        item = proc.prepare_vqa_training_sample(
            ex["image_id"],
            ex["question"],
            ex["answer"],
            max_length=cfg_d["max_seq_len"],
            reasoning_effort="off",
        )
        if item is not None:
            train_batches.append(item)
        if len(train_batches) >= max_samples:
            break

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg_d["lr"], betas=(0.9, 0.95))

    torch.cuda.reset_peak_memory_stats()
    history: list[dict] = []
    model.train()
    t_start = time.perf_counter()
    sample_ptr = 0

    for step in range(cfg_d["max_steps"]):
        if step < cfg_d["warmup_steps"]:
            lr_mult = (step + 1) / max(1, cfg_d["warmup_steps"])
        else:
            prog = (step - cfg_d["warmup_steps"]) / max(1, cfg_d["max_steps"] - cfg_d["warmup_steps"])
            lr_mult = (cfg_d["min_lr"] / cfg_d["lr"]) + (1.0 - cfg_d["min_lr"] / cfg_d["lr"]) * 0.5 * (
                1.0 + math.cos(math.pi * prog)
            )
        for g in opt.param_groups:
            g["lr"] = cfg_d["lr"] * lr_mult

        opt.zero_grad(set_to_none=True)
        step_t0 = time.perf_counter()
        accum_loss = 0.0
        accum_ce = 0.0
        for _ in range(cfg_d["grad_accum_steps"]):
            batch = train_batches[sample_ptr % len(train_batches)]
            sample_ptr += 1
            b_gpu = {k: v.to("cuda") for k, v in batch.items()}
            out = model(
                input_ids=b_gpu["input_ids"],
                attention_mask=b_gpu["attention_mask"],
                labels=b_gpu["labels"],
                pixel_values=b_gpu["pixel_values"],
                image_grid_thw=b_gpu["image_grid_thw"],
                mm_token_type_ids=b_gpu["mm_token_type_ids"],
                chunked_ce_chunk_size=cfg_d["chunked_ce_chunk_size"],
            )
            loss = out.loss / cfg_d["grad_accum_steps"]
            loss.backward()
            accum_loss += float(loss.item())
            accum_ce += float(out.ce_loss.item()) / cfg_d["grad_accum_steps"]

        gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item())
        opt.step()
        torch.cuda.synchronize()
        step_dt = time.perf_counter() - step_t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9

        rec = {
            "step": step + 1,
            "loss": accum_loss,
            "ce_loss": accum_ce,
            "grad_norm": gnorm,
            "step_time_s": step_dt,
            "peak_vram_gb": peak_gb,
            "lr": opt.param_groups[0]["lr"],
        }
        history.append(rec)
        if (step + 1) % 5 == 0 or step == 0:
            print(
                f"step {step+1:2d}/{cfg_d['max_steps']} | ce={accum_ce:.3f} | gnorm={gnorm:.2f} "
                f"| dt={step_dt:.2f}s | peak_vram={peak_gb:.1f} GB"
            )

    model.eval()
    for i, ex in enumerate(val_examples):
        pred = _evaluate_sample(gen, proc, ex)
        before_outputs[i]["after"] = pred
        print(f"[after  val {i}] Q: {ex['question'].strip()}\n  target: {ex['answer'].strip()}\n  pred  : {pred}")

    from safetensors.torch import save_file

    save_file(lora_state_dict(model), str(out_dir / "adapter_model.safetensors"))
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "history": history,
                "before_after": before_outputs,
                "total_time_s": time.perf_counter() - t_start,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                "trainable_params": trainable,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
