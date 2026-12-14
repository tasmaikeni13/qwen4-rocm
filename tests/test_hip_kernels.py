"""Forward + backward numerical parity tests for custom gfx942 HIP kernels."""

import pytest
import torch
import torch.nn.functional as F

from qwen4_rocm.ops.cross_entropy import chunked_linear_cross_entropy
from qwen4_rocm.ops.hip_loader import load_hip_kernels
from qwen4_rocm.ops.hyper_connection import fused_hc_combine, fused_hc_pre
from qwen4_rocm.ops.qsa_ops import fused_qsa_indexer_scores
from qwen4_rocm.ops.quant_ops import nvfp4_pack_kv, nvfp4_pack_kv_reference, nvfp4_unpack_kv, nvfp4_unpack_kv_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")


def _hip():
    mod = load_hip_kernels(verbose=True)
    assert mod is not None, "Expected custom gfx942 HIP extension to build and load"
    return mod


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape_cfg", [(2, 37, 4, 2048), (1, 19, 4, 256), (3, 11, 4, 300)])
def test_hc_kernels_fwd_bwd_parity(dtype, shape_cfg):
    _hip()
    bsz, seqlen, hc, hdim = shape_cfg
    torch.manual_seed(7)
    x0 = torch.randn(bsz, seqlen, hc * hdim, device="cuda", dtype=dtype, requires_grad=True)
    w_norm = (torch.randn(hc * hdim, device="cuda", dtype=dtype) * 0.05).detach().requires_grad_(True)
    w_down = (torch.randn(256, hc * hdim, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
    w_up = (torch.randn(hc * hdim, 256, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
    w_inj = (torch.randn(hc, hc * hdim, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
    blk0 = torch.randn(bsz, seqlen, hdim, device="cuda", dtype=dtype, requires_grad=True)

    # Pure PyTorch reference path
    from qwen4_rocm.model.hyper_connection import gated_residual_combine_reference, gated_residual_pre_reference

    x_ref = x0.detach().clone().requires_grad_(True)
    wn_ref = w_norm.detach().clone().requires_grad_(True)
    wd_ref = w_down.detach().clone().requires_grad_(True)
    wu_ref = w_up.detach().clone().requires_grad_(True)
    wi_ref = w_inj.detach().clone().requires_grad_(True)
    b_ref = blk0.detach().clone().requires_grad_(True)

    mix_ref, inj_ref = gated_residual_pre_reference(x_ref, wn_ref, wd_ref, wu_ref, wi_ref, hc, hdim, eps=1e-6)
    comb_ref = gated_residual_combine_reference(x_ref, b_ref, inj_ref)
    loss_ref = (mix_ref.float().pow(2).sum() * 0.1 + comb_ref.float().pow(2).sum() * 0.05)
    loss_ref.backward()

    # Custom HIP path
    mix_hip, inj_hip = fused_hc_pre(x0, w_norm, w_down, w_up, w_inj, hc, hdim, eps=1e-6)
    comb_hip = fused_hc_combine(x0, blk0, inj_hip)
    loss_hip = (mix_hip.float().pow(2).sum() * 0.1 + comb_hip.float().pow(2).sum() * 0.05)
    loss_hip.backward()

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(mix_hip.float(), mix_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(inj_hip.float(), inj_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(comb_hip.float(), comb_ref.float(), atol=atol, rtol=rtol)

    for g_hip, g_ref in [
        (x0.grad, x_ref.grad),
        (w_norm.grad, wn_ref.grad),
        (w_down.grad, wd_ref.grad),
        (w_up.grad, wu_ref.grad),
        (w_inj.grad, wi_ref.grad),
        (blk0.grad, b_ref.grad),
    ]:
        cos = F.cosine_similarity(g_hip.float().flatten(), g_ref.float().flatten(), dim=0).item()
        assert cos > (0.999 if dtype == torch.bfloat16 else 0.99999)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dims", [(97, 2048, 4096), (64, 512, 5003)])
def test_cross_entropy_hip_fwd_bwd_parity(dtype, dims):
    hip = _hip()
    rows, hidden, vocab = dims
    torch.manual_seed(11)

    x_hip = torch.randn(1, rows, hidden, device="cuda", dtype=dtype, requires_grad=True)
    w_hip = torch.randn(vocab, hidden, device="cuda", dtype=dtype, requires_grad=True)
    y = torch.randint(0, vocab, (1, rows), device="cuda")
    y[0, ::7] = -100

    x_ref = x_hip.detach().clone().requires_grad_(True)
    w_ref = w_hip.detach().clone().requires_grad_(True)

    loss_hip = chunked_linear_cross_entropy(x_hip, w_hip, y, chunk_size=32)
    loss_hip.backward()

    logits_ref = F.linear(x_ref, w_ref).float()
    loss_ref = F.cross_entropy(logits_ref.view(-1, vocab), y.view(-1), ignore_index=-100)
    loss_ref.backward()

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(loss_hip, loss_ref, atol=atol, rtol=1e-3)
    assert F.cosine_similarity(x_hip.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0).item() > 0.999
    assert F.cosine_similarity(w_hip.grad.float().flatten(), w_ref.grad.float().flatten(), dim=0).item() > 0.999
    assert hasattr(hip, "softmax_ce_fwd") and hasattr(hip, "softmax_ce_grad_inplace")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape_cfg", [(1, 128, 4, 96, 128), (2, 77, 4, 65, 96)])
def test_qsa_indexer_hip_fwd_bwd_parity(dtype, shape_cfg):
    _hip()
    bsz, tq, h_idx, n_blk, d_dim = shape_cfg
    torch.manual_seed(23)
    scale = d_dim**-0.5

    q_hip = torch.randn(bsz, tq, h_idx, d_dim, device="cuda", dtype=dtype, requires_grad=True)
    k_hip = torch.randn(bsz, n_blk, d_dim, device="cuda", dtype=dtype, requires_grad=True)
    q_ref = q_hip.detach().clone().requires_grad_(True)
    k_ref = k_hip.detach().clone().requires_grad_(True)

    s_hip = fused_qsa_indexer_scores(q_hip, k_hip, scale)
    s_ref = torch.matmul(q_ref.float(), k_ref.transpose(-1, -2).float().unsqueeze(1)).relu().sum(dim=-2) * scale

    g_up = torch.randn_like(s_hip)
    (s_hip * g_up).sum().backward()
    (s_ref * g_up).sum().backward()

    atol = 3e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(s_hip, s_ref, atol=atol, rtol=2e-2 if dtype == torch.bfloat16 else 1e-4)
    assert F.cosine_similarity(q_hip.grad.float().flatten(), q_ref.grad.float().flatten(), dim=0).item() > 0.999
    assert F.cosine_similarity(k_hip.grad.float().flatten(), k_ref.grad.float().flatten(), dim=0).item() > 0.999


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(2, 2, 137, 256), (1, 4, 33, 128)])
def test_nvfp4_kv_hip_exact_parity(dtype, shape):
    _hip()
    torch.manual_seed(31)
    x = torch.randn(*shape, device="cuda", dtype=dtype) * 2.5
    p_hip = nvfp4_pack_kv(x)
    p_ref = nvfp4_pack_kv_reference(x)
    assert torch.equal(p_hip, p_ref)

    u_hip = nvfp4_unpack_kv(p_hip, head_dim=shape[-1], dtype=torch.bfloat16)
    u_ref = nvfp4_unpack_kv_reference(p_ref, head_dim=shape[-1], dtype=torch.bfloat16)
    assert torch.equal(u_hip, u_ref)
