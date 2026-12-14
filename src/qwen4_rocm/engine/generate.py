"""Stateful multimodal generation engine with NVFP4 KV cache and MTP speculative decoding."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..model.qwen4 import Qwen4ForConditionalGeneration
from .cache import HybridCache


@dataclass
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    prefill_time_s: float
    decode_time_s: float
    tokens_per_sec: float
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    acceptance_rate: float = 0.0
    kv_cache_bytes: int = 0


@dataclass
class GenerationResult:
    output_ids: torch.Tensor
    text: str
    stats: GenerationStats


def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k, dim=-1)
        scaled = scaled.masked_fill(scaled < vals[..., -1:], float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class Qwen4Generator:
    """High-level stateful generator supporting BF16/NVFP4 KV cache and MTP speculative decode."""

    def __init__(self, model: Qwen4ForConditionalGeneration, processor: Any | None = None) -> None:
        self.model = model
        self.processor = processor
        self.config = model.config

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.95,
        kv_dtype: str = "bf16",
        use_mtp: bool = False,
        num_draft_steps: int = 3,
        eos_token_ids: tuple[int, ...] = (248046, 248044),
    ) -> GenerationResult:
        device = input_ids.device
        batch_size, prompt_len = input_ids.shape
        if batch_size != 1:
            raise ValueError("Stateful generator currently expects batch_size == 1.")
        if use_mtp and self.model.mtp is None:
            raise ValueError("use_mtp=True requested, but model has no MTP head.")

        self.model.eval()
        self.model.model.rope_deltas = None
        main_cache = HybridCache(self.config.text_config, kv_dtype=kv_dtype, include_mtp=False)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            cache=main_cache,
            compute_logits=True,
        )
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        next_token = _sample_next_token(out.logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p)
        generated: list[int] = [int(next_token.item())]
        cur_multi_hidden = out.multi_stream_hidden

        if int(next_token.item()) in eos_token_ids or max_new_tokens == 1:
            seq = torch.cat([input_ids, next_token], dim=1)
            mem = main_cache.memory_bytes()["total_bytes"]
            txt = self.processor.decode(generated) if self.processor is not None else ""
            return GenerationResult(
                output_ids=seq,
                text=txt,
                stats=GenerationStats(
                    prompt_tokens=prompt_len,
                    generated_tokens=len(generated),
                    prefill_time_s=t_prefill,
                    decode_time_s=0.0,
                    tokens_per_sec=0.0,
                    kv_cache_bytes=mem,
                ),
            )

        t_dec_start = time.perf_counter()
        drafted_total = 0
        accepted_total = 0

        if not use_mtp:
            cur_tok = next_token
            cur_pos = prompt_len
            while len(generated) < max_new_tokens:
                pos_3d = torch.full((3, 1, 1), cur_pos, device=device, dtype=torch.long)
                if self.model.model.rope_deltas is not None:
                    pos_3d = pos_3d + self.model.model.rope_deltas.unsqueeze(0)
                step_out = self.model(
                    input_ids=cur_tok,
                    position_ids=pos_3d,
                    cache=main_cache,
                    compute_logits=True,
                )
                cur_tok = _sample_next_token(
                    step_out.logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
                )
                tok_id = int(cur_tok.item())
                generated.append(tok_id)
                cur_pos += 1
                if tok_id in eos_token_ids:
                    break
        else:
            # Initialize MTP QSA cache over the prompt prefix + first sampled token
            mtp_cache = HybridCache(self.config.text_config, kv_dtype="bf16", include_mtp=True)
            rope_delta = (
                self.model.model.rope_deltas
                if self.model.model.rope_deltas is not None
                else torch.zeros((1, 1), dtype=torch.long, device=device)
            )
            # MTP runs on shifted tokens: [input_ids[1:], next_token] paired with pre-mixer states [0..N-1]
            mtp_input_ids = torch.cat([input_ids[:, 1:], next_token], dim=1)
            mtp_pos = (
                torch.arange(1, prompt_len + 1, device=device, dtype=torch.long)
                .view(1, 1, -1)
                .expand(3, 1, -1)
                + rope_delta.unsqueeze(0)
            )
            mtp_embeds = self.model.model.language_model.embed_tokens(mtp_input_ids)
            mtp_pos_emb = self.model.model.language_model.rotary_emb(mtp_embeds, mtp_pos)
            mtp_collapsed, mtp_multi, _ = self.model.mtp.forward_step(
                mtp_embeds,
                cur_multi_hidden,
                position_embeddings=mtp_pos_emb,
                cache=mtp_cache,
            )

            cur_verified_tok = next_token
            cur_logical_pos = prompt_len
            cur_draft_hidden = mtp_multi[:, -1:, :]
            cur_draft_logits = self.model.lm_head(mtp_collapsed[:, -1:, :])

            while len(generated) < max_new_tokens:
                # 1. Roll out up to num_draft_steps speculative draft tokens in the lightweight 1-layer MTP head
                k_steps = min(num_draft_steps, max_new_tokens - len(generated))
                draft_tokens = []
                d_tok = torch.argmax(cur_draft_logits[:, -1, :], dim=-1, keepdim=True)
                draft_tokens.append(d_tok)
                d_hidden = cur_draft_hidden
                for s in range(1, k_steps):
                    d_pos = torch.full((3, 1, 1), cur_logical_pos + s, device=device, dtype=torch.long) + rope_delta.unsqueeze(0)
                    d_emb = self.model.model.language_model.embed_tokens(d_tok)
                    d_pe = self.model.model.language_model.rotary_emb(d_emb, d_pos)
                    d_coll, d_hidden, _ = self.model.mtp.forward_step(
                        d_emb, d_hidden, position_embeddings=d_pe, cache=mtp_cache
                    )
                    d_tok = torch.argmax(self.model.lm_head(d_coll[:, -1, :]), dim=-1, keepdim=True)
                    draft_tokens.append(d_tok)

                draft_seq = torch.cat(draft_tokens, dim=1)  # [1, k_steps]
                candidate_seq = torch.cat([cur_verified_tok, draft_seq], dim=1)  # [1, 1 + k_steps]
                drafted_total += k_steps

                # 2. Target verification pass over [cur_verified_tok, d_1..d_k] with GDN/PLE state recording
                main_cache.activate_past_recording(num_steps=1 + k_steps)
                verify_pos = (
                    torch.arange(cur_logical_pos, cur_logical_pos + 1 + k_steps, device=device, dtype=torch.long)
                    .view(1, 1, -1)
                    .expand(3, 1, -1)
                    + rope_delta.unsqueeze(0)
                )
                verify_out = self.model(
                    input_ids=candidate_seq,
                    position_ids=verify_pos,
                    cache=main_cache,
                    compute_logits=True,
                )
                main_cache.deactivate_past_recording()

                target_preds = torch.argmax(verify_out.logits, dim=-1)  # [1, 1 + k_steps]
                num_accepted = 0
                for j in range(k_steps):
                    if int(draft_seq[0, j].item()) == int(target_preds[0, j].item()):
                        num_accepted += 1
                    else:
                        break

                accepted_total += num_accepted
                # Roll back main_cache cleanly to prefix + (1 + num_accepted) verified tokens
                new_prefix_len = cur_logical_pos + 1 + num_accepted
                main_cache.crop(new_prefix_len, accept_offset_from_end=num_accepted)
                # Restore exact Layer-2 PLE raw-token 2-token history from accepted tokens
                ctx_len = self.config.text_config.ngram_size - 1
                if ctx_len > 0:
                    # `generated` already ends with candidate_seq[:, 0] (cur_verified_tok),
                    # so append only the newly accepted draft tokens candidate_seq[:, 1 : 1 + num_accepted].
                    prev_tokens = torch.cat(
                        [input_ids, torch.tensor([generated], device=device, dtype=torch.long)],
                        dim=1,
                    )
                    if num_accepted > 0:
                        full_hist = torch.cat([prev_tokens, candidate_seq[:, 1 : 1 + num_accepted]], dim=1)
                    else:
                        full_hist = prev_tokens
                    for ple_st in main_cache.ple_states.values():
                        ple_st.token_context = full_hist[:, -ctx_len:].clone()

                # Emit accepted drafts + verified bonus token
                hit_eos = False
                for j in range(num_accepted):
                    tid = int(draft_seq[0, j].item())
                    generated.append(tid)
                    if tid in eos_token_ids or len(generated) >= max_new_tokens:
                        hit_eos = True
                        break
                if hit_eos:
                    break

                bonus_tok = target_preds[:, num_accepted : num_accepted + 1]
                bonus_id = int(bonus_tok.item())
                generated.append(bonus_id)
                if bonus_id in eos_token_ids or len(generated) >= max_new_tokens:
                    break

                # Synchronize MTP cache cleanly to match accepted tokens + bonus token
                if num_accepted == k_steps and k_steps > 0:
                    mtp_cache.crop(cur_logical_pos + k_steps - 1)
                    sync_toks = torch.cat([draft_seq[:, -1:], bonus_tok], dim=1)
                    sync_pos = (
                        torch.arange(cur_logical_pos + k_steps - 1, cur_logical_pos + k_steps + 1, device=device, dtype=torch.long)
                        .view(1, 1, -1)
                        .expand(3, 1, -1)
                        + rope_delta.unsqueeze(0)
                    )
                    cur_hidden_slice = verify_out.multi_stream_hidden[:, k_steps - 1 : k_steps + 1, :]
                else:
                    mtp_cache.crop(cur_logical_pos + num_accepted)
                    sync_toks = bonus_tok
                    sync_pos = (
                        torch.full((3, 1, 1), new_prefix_len, device=device, dtype=torch.long)
                        + rope_delta.unsqueeze(0)
                    )
                    cur_hidden_slice = verify_out.multi_stream_hidden[:, num_accepted : num_accepted + 1, :]

                cur_verified_tok = bonus_tok
                cur_logical_pos = new_prefix_len
                sync_emb = self.model.model.language_model.embed_tokens(sync_toks)
                sync_pe = self.model.model.language_model.rotary_emb(sync_emb, sync_pos)
                sync_coll, cur_draft_hidden, _ = self.model.mtp.forward_step(
                    sync_emb, cur_hidden_slice, position_embeddings=sync_pe, cache=mtp_cache
                )
                cur_draft_hidden = cur_draft_hidden[:, -1:, :]
                cur_draft_logits = self.model.lm_head(sync_coll[:, -1:, :])

        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t_dec_start
        mem = main_cache.memory_bytes()["total_bytes"]
        out_seq = torch.cat([input_ids, torch.tensor([generated], device=device, dtype=torch.long)], dim=1)
        txt = self.processor.decode(generated) if self.processor is not None else ""
        acc_rate = (accepted_total / drafted_total) if drafted_total > 0 else 0.0
        tok_s = (len(generated) - 1) / max(t_decode, 1e-6)
        return GenerationResult(
            output_ids=out_seq,
            text=txt,
            stats=GenerationStats(
                prompt_tokens=prompt_len,
                generated_tokens=len(generated),
                prefill_time_s=t_prefill,
                decode_time_s=t_decode,
                tokens_per_sec=tok_s,
                drafted_tokens=drafted_total,
                accepted_draft_tokens=accepted_total,
                acceptance_rate=acc_rate,
                kv_cache_bytes=mem,
            ),
        )
