"""Proof 1: Verify exact forward logit parity against Hugging Face Qwen/Qwen4-35B-A3B.

Checks Text + Layer-2 Engram (host-offloaded) + 27-layer Vision + M-RoPE + MTP
head on real prompts and multi-resolution images on 1x MI300X.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

from qwen4_rocm.data.multimodal import Qwen4ProcessorWrapper
from qwen4_rocm.model.weights import load_qwen4_weights, resolve_snapshot_dir


def _make_test_images() -> tuple[Image.Image, Image.Image]:
    # Image 1: 256x256 geometric diagram
    img1 = Image.new("RGB", (256, 256), color=(240, 244, 248))
    d1 = ImageDraw.Draw(img1)
    d1.rectangle([30, 30, 140, 140], fill=(20, 90, 210), outline=(0, 0, 0), width=3)
    d1.ellipse([120, 110, 225, 215], fill=(220, 50, 50), outline=(0, 0, 0), width=3)

    # Image 2: non-square 448x320 striped bar pattern (tests dynamic-resolution M-RoPE)
    img2 = Image.new("RGB", (448, 320), color=(255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]
    for i, c in enumerate(colors):
        x0 = 40 + i * 95
        h = 70 + i * 45
        d2.rectangle([x0, 280 - h, x0 + 60, 280], fill=c)
    return img1, img2


def _metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.float()
    bf = b.float()
    diff = (af - bf).abs()
    cos = torch.nn.functional.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()
    top1_a = int(af.argmax(dim=-1).item())
    top1_b = int(bf.argmax(dim=-1).item())
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "cosine": float(cos),
        "top1_match": float(top1_a == top1_b),
        "hf_top1": top1_a,
        "ours_top1": top1_b,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--out", default="logs/proof1_parity.json")
    args = parser.parse_args()

    snap = resolve_snapshot_dir(args.model)
    proc_wrap = Qwen4ProcessorWrapper(snap)
    img1, img2 = _make_test_images()

    text_batch = proc_wrap.prepare_inputs(
        [{"role": "user", "content": "Derive the eigenvalues of [[2, 1], [1, 2]] concisely."}],
        add_generation_prompt=True,
        reasoning_effort="off",
        device="cuda",
    )
    img1_batch = proc_wrap.prepare_inputs(
        [{"role": "user", "content": [{"type": "image", "image": img1}, {"type": "text", "text": "What shapes and colors are shown?"}]}],
        add_generation_prompt=True,
        reasoning_effort="off",
        device="cuda",
    )
    img2_batch = proc_wrap.prepare_inputs(
        [{"role": "user", "content": [{"type": "image", "image": img2}, {"type": "text", "text": "How many colored bars are in this chart?"}]}],
        add_generation_prompt=True,
        reasoning_effort="off",
        device="cuda",
    )

    print("[parity] loading official Hugging Face Qwen4MoeForConditionalGeneration...")
    hf_model = Qwen4MoeForConditionalGeneration.from_pretrained(
        snap,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    hf_model.eval()

    # Check HF reference outputs (full sequence logits + last-token logits + hidden state)
    hf_text_out = hf_model(**text_batch, output_hidden_states=True)
    hf_img1_out = hf_model(**img1_batch, output_hidden_states=True)
    hf_img2_out = hf_model(**img2_batch, output_hidden_states=True)

    ref_data = {
        "text_last": hf_text_out.logits[0, -1].cpu(),
        "text_all": hf_text_out.logits[0].cpu(),
        "img1_last": hf_img1_out.logits[0, -1].cpu(),
        "img2_last": hf_img2_out.logits[0, -1].cpu(),
        "img1_vis_pool": hf_img1_out.image_outputs.pooler_output[0].cpu(),
    }

    del hf_model, hf_text_out, hf_img1_out, hf_img2_out
    gc.collect()
    torch.cuda.empty_cache()

    print("[parity] loading qwen4-rocm (host-offloaded Engram + 27L Vision + 40L Hybrid + MTP)...")
    our_model = load_qwen4_weights(
        snap,
        device="cuda",
        dtype=torch.bfloat16,
        offload_engram_to_host=True,
        load_mtp=True,
        load_vision=True,
    )
    our_model.eval()

    our_text = our_model(input_ids=text_batch["input_ids"], attention_mask=text_batch["attention_mask"])
    our_img1 = our_model(
        input_ids=img1_batch["input_ids"],
        attention_mask=img1_batch["attention_mask"],
        pixel_values=img1_batch["pixel_values"],
        image_grid_thw=img1_batch["image_grid_thw"],
        mm_token_type_ids=img1_batch["mm_token_type_ids"],
    )
    our_img2 = our_model(
        input_ids=img2_batch["input_ids"],
        attention_mask=img2_batch["attention_mask"],
        pixel_values=img2_batch["pixel_values"],
        image_grid_thw=img2_batch["image_grid_thw"],
        mm_token_type_ids=img2_batch["mm_token_type_ids"],
    )
    our_vis1 = our_model.model.visual(img1_batch["pixel_values"], img1_batch["image_grid_thw"]).cpu()

    # MTP forward verification: predict t+2 token conditioned on prompt[1:] + predicted t+1
    next_tok = our_text.logits[:, -1:].argmax(dim=-1)
    mtp_ids = torch.cat([text_batch["input_ids"][:, 1:], next_tok], dim=1)
    mtp_emb = our_model.model.language_model.embed_tokens(mtp_ids)
    pos = torch.arange(1, mtp_ids.shape[1] + 1, device="cuda").view(1, 1, -1).expand(3, 1, -1)
    mtp_pe = our_model.model.language_model.rotary_emb(mtp_emb, pos)
    mtp_h, mtp_multi, _ = our_model.mtp.forward_step(mtp_emb, our_text.multi_stream_hidden, mtp_pe)
    mtp_logits = our_model.lm_head(mtp_h[:, -1:])
    mtp_top5 = torch.topk(mtp_logits[0, -1], 5).indices.tolist()

    results = {
        "text_last_token": _metrics(ref_data["text_last"], our_text.logits[0, -1].cpu()),
        "text_all_tokens_cos": float(
            torch.nn.functional.cosine_similarity(
                ref_data["text_all"].float().flatten(), our_text.logits[0].cpu().float().flatten(), dim=0
            ).item()
        ),
        "vision_pooler_cos": float(
            torch.nn.functional.cosine_similarity(
                ref_data["img1_vis_pool"].float().flatten(), our_vis1.float().flatten(), dim=0
            ).item()
        ),
        "image_256x256_last_token": _metrics(ref_data["img1_last"], our_img1.logits[0, -1].cpu()),
        "image_448x320_last_token": _metrics(ref_data["img2_last"], our_img2.logits[0, -1].cpu()),
        "mtp_step_finite": bool(torch.isfinite(mtp_logits).all().item()),
        "mtp_top1_token": proc_wrap.decode([mtp_top5[0]]),
        "mtp_top5_tokens": [proc_wrap.decode([t]) for t in mtp_top5],
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
