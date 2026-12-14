import torch

from qwen4_rocm.config import Qwen4Config
from qwen4_rocm.model.qwen4 import Qwen4ForConditionalGeneration


def _tiny_cfg() -> Qwen4Config:
    return Qwen4Config.from_dict(
        {
            "language_model_only": False,
            "image_token_id": 250,
            "video_token_id": 251,
            "vision_start_token_id": 252,
            "vision_end_token_id": 253,
            "text_config": {
                "vocab_size": 256,
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "full_attention_interval": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "partial_rotary_factor": 0.5,
                "mrope_section": [3, 3, 2],
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "hc_count": 4,
                "hc_lowrank": 16,
                "ple_layer_ids": [2],
                "ple_embed_dim": 64,
                "ngram_vocab_size_base": 128,
                "make_ngram_vocab_size_divisible_by": 16,
                "heads_per_ngram": 2,
                "num_mtp_layers": 1,
            },
            "vision_config": {
                "depth": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "patch_size": 4,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 64,
                "num_position_embeddings": 16,
            },
        }
    )


def test_multimodal_forward_backward_smoke():
    cfg = _tiny_cfg()
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.bfloat16)
    # 1 image of grid [1, 4, 4] -> 4 merged tokens
    input_ids = torch.randint(0, 200, (1, 20), device="cuda")
    input_ids[0, 3:7] = cfg.image_token_id
    mm_types = torch.zeros_like(input_ids, dtype=torch.int32)
    mm_types[0, 3:7] = 1
    pixel_values = torch.randn(16, 3 * 2 * 4 * 4, device="cuda", dtype=torch.bfloat16)
    grid_thw = torch.tensor([[1, 4, 4]], device="cuda", dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :7] = -100

    out = model(
        input_ids=input_ids,
        labels=labels,
        pixel_values=pixel_values,
        image_grid_thw=grid_thw,
        mm_token_type_ids=mm_types,
        chunked_ce_chunk_size=8,
        compute_mtp_loss=True,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.lm_head.weight.grad is not None
    assert model.model.visual.merger.linear_fc2.weight.grad is not None


def test_freeze_knobs():
    cfg = _tiny_cfg()
    model = Qwen4ForConditionalGeneration(cfg)
    model.configure_freezing(
        freeze_vision_tower=True,
        freeze_merger=False,
        freeze_engram=True,
        freeze_qsa_indexers=True,
        freeze_decoder=False,
    )
    assert not model.model.visual.blocks[0].mlp.linear_fc1.weight.requires_grad
    assert model.model.visual.merger.linear_fc1.weight.requires_grad
    assert not model.model.language_model.layers[1].ple.key_proj.weight.requires_grad
    assert not model.model.language_model.layers[3].self_attn.indexer.index_qk_proj.weight.requires_grad
    assert model.model.language_model.layers[0].linear_attn.in_proj_qkv.weight.requires_grad
