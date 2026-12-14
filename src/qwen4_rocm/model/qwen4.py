"""Full Qwen4-35B-A3B model: Hybrid 40L backbone + Vision + Layer-2 Engram + MTP."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import Qwen4Config, Qwen4TextConfig
from .engram import PLELayer
from .gated_deltanet import GatedDeltaNet
from .hyper_connection import GatedResidual
from .moe import Qwen4SparseMoeBlock, compute_router_aux_loss
from .mtp import Qwen4MTPHead
from .qsa import QwenSparseAttention, create_compression_mask
from .rope import Qwen4TextRotaryEmbedding
from .vision import Qwen4VisionModel


@dataclass
class Qwen4Output:
    """Structured output returned by Qwen4 models."""

    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    mtp_loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    multi_stream_hidden: torch.Tensor | None = None
    router_logits: tuple[torch.Tensor, ...] | None = None
    cache: Any | None = None


class Qwen4DecoderLayer(nn.Module):
    """Single hybrid Qwen4 decoder layer (GDN or QSA + 4-stream HC + MoE + optional Layer-2 PLE)."""

    def __init__(self, config: Qwen4TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = QwenSparseAttention(config, layer_idx)

        self.mlp = Qwen4SparseMoeBlock(config)
        ple_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if (layer_idx + 1) in config.ple_layer_ids
            else None
        )
        self.ple = PLELayer(config, layer_idx, ple_index) if ple_index is not None else None
        self.attn_hyper_connection = GatedResidual(config, use_combine=True)
        self.mlp_hyper_connection = GatedResidual(config, use_combine=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        compression_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        ple_input_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states,
                ple_input_ids,
                cache=cache,
                conv_mask=conv_mask,
                seq_idx=seq_idx,
            )

        attn_in, hyper_in, inj = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(
                attn_in,
                cache=cache,
                attention_mask=conv_mask,
                cu_seqlens=cu_seqlens,
                seq_idx=seq_idx,
            )
        else:
            attn_out = self.self_attn(
                attn_in,
                position_embeddings=position_embeddings,
                compression_mask=compression_mask,
                cache=cache,
                cu_seqlens=cu_seqlens,
            )
        hidden_states = self.attn_hyper_connection.combine(hyper_in, attn_out, inj)

        mlp_in, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        mlp_out, router_logits = self.mlp(mlp_in)
        hidden_states = self.mlp_hyper_connection.combine(hyper_in, mlp_out, inj)
        return hidden_states, router_logits


class Qwen4TextModel(nn.Module):
    """40-layer hybrid GDN+QSA+HC+Engram+MoE language backbone."""

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen4DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.rotary_emb = Qwen4TextRotaryEmbedding(config)
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False)
        self.activation_checkpointing = False
        # Optionally keep Engram-bearing layer eager when activation-checkpointing
        # to keep host-offload transfers out of backward recomputation
        self.checkpoint_ple_layer = False

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        ple_input_ids: torch.Tensor | None = None,
        cache: Any | None = None,
        cu_seqlens: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        batch_size, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device

        if self.config.ple_layer_ids and ple_input_ids is None:
            if input_ids is None:
                raise ValueError("ple_input_ids must be provided when inputs_embeds are passed with PLE enabled.")
            ple_input_ids = input_ids

        if position_ids is None:
            past_seen = cache.get_seq_length() if cache is not None else 0
            pos_1d = torch.arange(past_seen, past_seen + seq_len, device=device, dtype=torch.long)
            position_ids = pos_1d.view(1, 1, -1).expand(3, batch_size, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        conv_mask = None
        if attention_mask is not None and attention_mask.ndim == 2 and seq_len > 1:
            if not torch.all(attention_mask == 1):
                conv_mask = attention_mask[:, -seq_len:].contiguous()

        if self.config.ple_layer_ids and conv_mask is not None and ple_input_ids is not None:
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, self.config.canonical_eos_token_id)

        # Infer seq_idx from cu_seqlens when packed THD sequences are supplied
        if cu_seqlens is not None and seq_idx is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            seq_idx = torch.repeat_interleave(
                torch.arange(len(lengths), device=device, dtype=torch.int32),
                lengths,
            ).unsqueeze(0)

        # Locate the first QSA layer to compute the shared compression mask once per forward
        first_qsa_idx = next(
            (i for i, lt in enumerate(self.config.layer_types) if lt == "indexed_attention"),
            None,
        )
        compression_mask = (
            create_compression_mask(
                batch_size,
                seq_len,
                attention_mask=attention_mask,
                device=device,
                cache=cache,
                layer_idx=first_qsa_idx,
                group_size=self.config.indexer_compress_ratio,
                cu_seqlens=cu_seqlens,
            )
            if first_qsa_idx is not None
            else None
        )

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds.repeat(1, 1, self.config.hc_count)
        all_router_logits: list[torch.Tensor] = []

        for layer in self.layers:
            use_ckpt = (
                self.activation_checkpointing
                and self.training
                and (layer.ple is None or self.checkpoint_ple_layer)
            )
            if use_ckpt:
                def _layer_fn(hs, _layer=layer):
                    return _layer(
                        hs,
                        position_embeddings=position_embeddings,
                        compression_mask=compression_mask,
                        conv_mask=conv_mask,
                        cache=None,
                        ple_input_ids=ple_input_ids,
                        cu_seqlens=cu_seqlens,
                        seq_idx=seq_idx,
                    )

                hidden_states, r_logits = checkpoint(_layer_fn, hidden_states, use_reentrant=False)
            else:
                hidden_states, r_logits = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    compression_mask=compression_mask,
                    conv_mask=conv_mask,
                    cache=cache,
                    ple_input_ids=ple_input_ids,
                    cu_seqlens=cu_seqlens,
                    seq_idx=seq_idx,
                )
            all_router_logits.append(r_logits)

        multi_stream_hidden = hidden_states
        collapsed_hidden = self.hyper_connection_mixer(multi_stream_hidden)
        return collapsed_hidden, multi_stream_hidden, tuple(all_router_logits)


class Qwen4Model(nn.Module):
    """Multimodal container pairing Vision Transformer + M-RoPE + Qwen4TextModel."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.visual = None if config.language_model_only else Qwen4VisionModel(config.vision_config)
        self.language_model = Qwen4TextModel(config.text_config)
        self.rope_deltas: torch.Tensor | None = None

    def get_vision_position_ids(
        self, start_position: int, grid_thw: torch.Tensor, spatial_merge_size: int, device: torch.device
    ) -> torch.Tensor:
        llm_t = int(grid_thw[0].item())
        llm_h = int(grid_thw[1].item()) // spatial_merge_size
        llm_w = int(grid_thw[2].item()) // spatial_merge_size
        pos_t = torch.arange(llm_t, device=device) + start_position
        pos_h = torch.arange(llm_h, device=device) + start_position
        pos_w = torch.arange(llm_w, device=device) + start_position
        tg, hg, wg = torch.meshgrid(pos_t, pos_h, pos_w, indexing="ij")
        return torch.stack([tg, hg, wg], dim=0).reshape(3, -1)

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        position_ids = torch.zeros(3, input_ids.shape[0], input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        mrope_deltas = []
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for b_idx, cur_ids in enumerate(input_ids):
            tok_types = mm_token_type_ids[b_idx]
            if attention_mask is not None:
                valid_mask = attention_mask[b_idx].bool()
                cur_ids = cur_ids[valid_mask]
                tok_types = tok_types[valid_mask]

            groups = []
            for key, grp in itertools.groupby(enumerate(tok_types.tolist()), lambda x: x[1]):
                grp = list(grp)
                groups.append((key, grp[0][0], grp[-1][0] + 1))

            cur_pos = 0
            pos_chunks = []
            for modality_type, start_idx, end_idx in groups:
                if modality_type == 0:
                    tlen = end_idx - start_idx
                    pos_chunks.append(
                        torch.arange(tlen, device=input_ids.device).view(1, -1).expand(3, -1) + cur_pos
                    )
                    cur_pos += tlen
                else:
                    grid_thw = next(grid_iters[modality_type])
                    v_pos = self.get_vision_position_ids(cur_pos, grid_thw, spatial_merge_size, input_ids.device)
                    pos_chunks.append(v_pos)
                    cur_pos = int(v_pos.max().item()) + 1

            llm_pos = torch.cat(pos_chunks, dim=1)
            if attention_mask is not None:
                position_ids[:, b_idx, attention_mask[b_idx].bool()] = llm_pos
            else:
                position_ids[:, b_idx] = llm_pos
            mrope_deltas.append(llm_pos.max() + 1 - len(cur_ids))

        return position_ids, torch.tensor(mrope_deltas, device=input_ids.device).unsqueeze(1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        cache: Any | None = None,
        cu_seqlens: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        inputs_embeds = self.language_model.embed_tokens(input_ids)

        if self.visual is not None and pixel_values is not None:
            img_feats = self.visual(pixel_values, image_grid_thw).to(inputs_embeds.device, inputs_embeds.dtype)
            img_mask = (input_ids == self.config.image_token_id).unsqueeze(-1)
            inputs_embeds = inputs_embeds.masked_scatter(img_mask, img_feats)

        if self.visual is not None and pixel_values_videos is not None:
            vid_feats = self.visual(pixel_values_videos, video_grid_thw).to(inputs_embeds.device, inputs_embeds.dtype)
            vid_mask = (input_ids == self.config.video_token_id).unsqueeze(-1)
            inputs_embeds = inputs_embeds.masked_scatter(vid_mask, vid_feats)

        if position_ids is None:
            has_mm = image_grid_thw is not None or video_grid_thw is not None
            cache_len = cache.get_seq_length() if cache is not None else 0
            if has_mm and mm_token_type_ids is not None and (cache_len == 0 or self.rope_deltas is None):
                position_ids, self.rope_deltas = self.get_rope_index(
                    input_ids,
                    mm_token_type_ids=mm_token_type_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                )
            elif self.rope_deltas is not None and cache_len > 0:
                pos_1d = torch.arange(cache_len, cache_len + input_ids.shape[1], device=input_ids.device)
                position_ids = pos_1d.view(1, 1, -1).expand(3, input_ids.shape[0], -1) + self.rope_deltas
            elif cu_seqlens is not None:
                # Reset 3-axis positions independently for each packed document
                lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                starts = torch.repeat_interleave(cu_seqlens[:-1], lengths)
                pos_1d = torch.arange(input_ids.shape[1], device=input_ids.device) - starts
                position_ids = pos_1d.view(1, 1, -1).expand(3, 1, -1)

        return self.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            ple_input_ids=input_ids,
            cache=cache,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
        )


class Qwen4ForConditionalGeneration(nn.Module):
    """End-to-end multimodal Qwen4 model supporting chunked 248K-vocab CE and MTP."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen4Model(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )
        self.mtp = (
            Qwen4MTPHead(config.text_config) if config.text_config.num_mtp_layers > 0 else None
        )
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def configure_freezing(
        self,
        *,
        freeze_vision_tower: bool = False,
        freeze_merger: bool = False,
        freeze_engram: bool = True,
        freeze_qsa_indexers: bool = True,
        freeze_decoder: bool = False,
        freeze_lm_head: bool = False,
        freeze_mtp: bool = False,
    ) -> None:
        """Expose fine-grained parameter freeze/unfreeze controls for training."""
        if self.model.visual is not None:
            for name, p in self.model.visual.named_parameters():
                if name.startswith("merger."):
                    p.requires_grad_(not freeze_merger)
                else:
                    p.requires_grad_(not freeze_vision_tower)

        for name, p in self.model.language_model.named_parameters():
            if ".ple." in name:
                p.requires_grad_(not freeze_engram)
            elif ".indexer." in name:
                p.requires_grad_(not freeze_qsa_indexers)
            else:
                p.requires_grad_(not freeze_decoder)

        # Toggle host Engram buffer grad tracking if present
        for layer in self.model.language_model.layers:
            if layer.ple is not None:
                layer.ple.ple_embedding.host_trainable = not freeze_engram

        for p in self.lm_head.parameters():
            p.requires_grad_(not freeze_lm_head)

        if self.mtp is not None:
            for name, p in self.mtp.named_parameters():
                if ".indexer." in name and freeze_qsa_indexers:
                    p.requires_grad_(False)
                else:
                    p.requires_grad_(not freeze_mtp)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        cache: Any | None = None,
        cu_seqlens: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
        chunked_ce_chunk_size: int | None = 4096,
        compute_mtp_loss: bool = False,
        compute_logits: bool = True,
    ) -> Qwen4Output:
        collapsed_hidden, multi_stream_hidden, router_logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            cache=cache,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
        )

        logits = None
        ce_loss = None
        aux_loss = None
        mtp_loss = None
        total_loss = None

        if labels is not None:
            shift_hidden = collapsed_hidden[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if cu_seqlens is not None:
                # Never predict across packed document boundaries
                boundary_pos = cu_seqlens[1:-1] - 1
                if boundary_pos.numel() > 0:
                    shift_labels = shift_labels.clone()
                    shift_labels[:, boundary_pos] = -100

            if chunked_ce_chunk_size is not None and chunked_ce_chunk_size > 0:
                from ..ops.cross_entropy import chunked_linear_cross_entropy

                ce_loss = chunked_linear_cross_entropy(
                    shift_hidden,
                    self.lm_head.weight,
                    shift_labels,
                    chunk_size=chunked_ce_chunk_size,
                )
            else:
                logits = self.lm_head(collapsed_hidden)
                shift_logits = logits[:, :-1, :].reshape(-1, self.config.text_config.vocab_size)
                ce_loss = F.cross_entropy(shift_logits.float(), shift_labels.reshape(-1), ignore_index=-100)

            aux_loss = compute_router_aux_loss(
                router_logits,
                num_experts=self.config.text_config.num_experts,
                top_k=self.config.text_config.num_experts_per_tok,
                attention_mask=attention_mask,
            )
            total_loss = ce_loss + self.config.text_config.router_aux_loss_coef * aux_loss.to(ce_loss.device)

            if compute_mtp_loss and self.mtp is not None and input_ids.shape[1] >= 3:
                # At position t, main backbone produced multi_stream_hidden[:, t] predicting t+1;
                # MTP consumes embed(t+1) + multi_stream_hidden[:, t] to predict t+2.
                mtp_next_embeds = self.model.language_model.embed_tokens(input_ids[:, 1:-1])
                mtp_prev_h = multi_stream_hidden[:, :-2, :]
                pos_mtp = (
                    torch.arange(1, input_ids.shape[1] - 1, device=input_ids.device)
                    .view(1, 1, -1)
                    .expand(3, input_ids.shape[0], -1)
                )
                mtp_pos_emb = self.model.language_model.rotary_emb(mtp_next_embeds, pos_mtp)
                mtp_hidden, _, _ = self.mtp.forward_step(
                    mtp_next_embeds,
                    mtp_prev_h,
                    position_embeddings=mtp_pos_emb,
                )
                mtp_labels = labels[:, 2:].contiguous()
                if chunked_ce_chunk_size is not None and chunked_ce_chunk_size > 0:
                    from ..ops.cross_entropy import chunked_linear_cross_entropy

                    mtp_loss = chunked_linear_cross_entropy(
                        mtp_hidden,
                        self.lm_head.weight,
                        mtp_labels,
                        chunk_size=chunked_ce_chunk_size,
                    )
                else:
                    mtp_logits = self.lm_head(mtp_hidden)
                    mtp_loss = F.cross_entropy(
                        mtp_logits.reshape(-1, self.config.text_config.vocab_size).float(),
                        mtp_labels.reshape(-1),
                        ignore_index=-100,
                    )
                total_loss = total_loss + self.config.text_config.mtp_loss_coef * mtp_loss
        elif compute_logits:
            logits = self.lm_head(collapsed_hidden)

        return Qwen4Output(
            loss=total_loss,
            ce_loss=ce_loss,
            aux_loss=aux_loss,
            mtp_loss=mtp_loss,
            logits=logits,
            last_hidden_state=collapsed_hidden,
            multi_stream_hidden=multi_stream_hidden,
            router_logits=router_logits,
            cache=cache,
        )


class Qwen4ForCausalLM(Qwen4ForConditionalGeneration):
    """Text-only convenience wrapper over Qwen4ForConditionalGeneration."""

    def __init__(self, config: Qwen4TextConfig | Qwen4Config) -> None:
        if isinstance(config, Qwen4TextConfig):
            config = Qwen4Config(text_config=config, language_model_only=True)
        super().__init__(config)
