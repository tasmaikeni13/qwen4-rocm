from pathlib import Path

import torch

from qwen4_rocm.config import Qwen4Config
from qwen4_rocm.model.engram import NGramEmbedding, PLELayer


def test_official_engram_layout_count():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "qwen4_35b_a3b.json"
    cfg = Qwen4Config.from_pretrained(cfg_path)
    tcfg = cfg.text_config
    # Verify deterministic prime-table sizing without allocating 41 GB
    from qwen4_rocm.model.engram import _find_nth_prime_after, build_layer_multipliers

    total = 0
    for h in range(16):
        total += _find_nth_prime_after(tcfg.ngram_vocab_size_base - 1, h + 1)
    padded = ((total + 511) // 512) * 512
    assert padded == 160_003_584
    mults = build_layer_multipliers(tcfg.vocab_size, 3, 0, 1234).tolist()
    assert mults == [23703573157769, 20109073645365, 8052911324071]


def test_engram_host_offload_matches_gpu_resident():
    cfg = Qwen4Config.from_dict(
        {
            "language_model_only": True,
            "text_config": {
                "vocab_size": 512,
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "partial_rotary_factor": 0.5,
                "mrope_section": [3, 3, 2],
                "indexer_head_dim": 16,
                "indexer_budget": 16,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "num_experts": 4,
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
                "ple_offload_to_host": False,
                "num_mtp_layers": 0,
            },
        }
    )
    torch.manual_seed(0)
    ple_gpu = PLELayer(cfg.text_config, layer_idx=1, ple_layer_index=0).to("cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 500, (2, 19), device="cuda")
    hs = torch.randn(2, 19, 4 * 64, device="cuda", dtype=torch.bfloat16)
    ref = ple_gpu(hs, ids)

    ple_gpu.ple_embedding.set_offload_to_host(True)
    off = ple_gpu(hs, ids)
    assert ple_gpu.ple_embedding.ngram_embedding_host.device.type == "cpu"
    torch.testing.assert_close(ref, off, atol=0.0, rtol=0.0)
