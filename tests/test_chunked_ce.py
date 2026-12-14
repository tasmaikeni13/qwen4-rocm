import torch
import torch.nn.functional as F

from qwen4_rocm.ops.cross_entropy import chunked_linear_cross_entropy


def test_chunked_linear_ce_exact_gradient_equivalence():
    torch.manual_seed(7)
    b, t, h, v = 2, 17, 128, 1024
    x = torch.randn(b, t, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(v, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, v, (b, t), device="cuda")
    labels[0, :5] = -100
    labels[1, -3:] = -100

    # Reference full-materialized FP32 cross-entropy
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    logits_ref = F.linear(x_ref, w_ref).float()
    loss_ref = F.cross_entropy(logits_ref.view(-1, v), labels.view(-1), ignore_index=-100)
    loss_ref.backward()

    loss_chunk = chunked_linear_cross_entropy(x, w, labels, chunk_size=7)
    loss_chunk.backward()

    torch.testing.assert_close(loss_chunk, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=5e-3, rtol=5e-3)
