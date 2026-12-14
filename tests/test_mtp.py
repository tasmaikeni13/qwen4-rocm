import torch

from qwen4_rocm.config import Qwen4Config
from qwen4_rocm.engine.generate import Qwen4Generator
from qwen4_rocm.model.qwen4 import Qwen4ForConditionalGeneration


def test_mtp_speculative_matches_greedy_baseline():
    torch.manual_seed(3)
    cfg = Qwen4Config.from_dict(
        {
            "language_model_only": True,
            "text_config": {
                "vocab_size": 128,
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
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "hc_count": 4,
                "hc_lowrank": 16,
                "ple_layer_ids": [2],
                "ple_embed_dim": 64,
                "ngram_vocab_size_base": 64,
                "make_ngram_vocab_size_divisible_by": 16,
                "heads_per_ngram": 2,
                "num_mtp_layers": 1,
            },
        }
    )
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.float32)
    gen = Qwen4Generator(model)
    prompt = torch.randint(5, 100, (1, 14), device="cuda")

    base = gen.generate(prompt, max_new_tokens=16, temperature=0.0, use_mtp=False, eos_token_ids=(999,))
    spec = gen.generate(prompt, max_new_tokens=16, temperature=0.0, use_mtp=True, num_draft_steps=3, eos_token_ids=(999,))

    assert torch.equal(base.output_ids, spec.output_ids)
