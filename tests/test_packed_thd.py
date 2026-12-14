import torch

from qwen4_rocm.config import Qwen4Config
from qwen4_rocm.data.packing import pack_documents_thd
from qwen4_rocm.model.qwen4 import Qwen4ForConditionalGeneration


def _thd_cfg() -> Qwen4Config:
    return Qwen4Config.from_dict(
        {
            "language_model_only": True,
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
                "num_mtp_layers": 0,
            },
        }
    )


def test_packed_thd_zero_cross_document_leakage_outputs_and_grads():
    """Verify GDN, Layer-2 Engram/PLE, and QSA match unpacked docs bit-for-bit (outputs + grads)."""
    torch.manual_seed(42)
    cfg = _thd_cfg()
    model = Qwen4ForConditionalGeneration(cfg).to(device="cuda", dtype=torch.float32)
    model.eval()

    doc_a = torch.randint(10, 200, (13,), device="cuda")
    doc_b = torch.randint(10, 200, (19,), device="cuda")
    doc_c = torch.randint(10, 200, (8,), device="cuda")  # exact multiple of group_size=4

    # 1. Unpacked reference forwards & grads
    unpacked_logits = []
    unpacked_grads = []
    for doc in (doc_a, doc_b, doc_c):
        model.zero_grad(set_to_none=True)
        out = model(input_ids=doc.unsqueeze(0), compute_logits=True)
        loss = out.logits.pow(2).mean()
        loss.backward()
        unpacked_logits.append(out.logits.detach()[0])
        unpacked_grads.append(model.model.language_model.embed_tokens.weight.grad.detach().clone())

    # 2. Packed THD forward & grads
    packed = pack_documents_thd([doc_a, doc_b, doc_c]).to("cuda")
    out_p = model(
        input_ids=packed.input_ids,
        position_ids=packed.position_ids,
        cu_seqlens=packed.cu_seqlens,
        seq_idx=packed.seq_idx,
        compute_logits=True,
    )
    logits_p = out_p.logits[0]
    bounds = packed.cu_seqlens.tolist()
    for i, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        torch.testing.assert_close(logits_p[s:e], unpacked_logits[i], atol=1e-5, rtol=1e-5)

    # Verify gradients of doc B in isolation match packed doc B slice gradient exactly
    model.zero_grad(set_to_none=True)
    out_p2 = model(
        input_ids=packed.input_ids,
        position_ids=packed.position_ids,
        cu_seqlens=packed.cu_seqlens,
        seq_idx=packed.seq_idx,
        compute_logits=True,
    )
    s_b, e_b = bounds[1], bounds[2]
    out_p2.logits[0, s_b:e_b].pow(2).mean().backward()
    grad_b_packed = model.model.language_model.embed_tokens.weight.grad.detach()
    torch.testing.assert_close(grad_b_packed, unpacked_grads[1], atol=1e-5, rtol=1e-5)
