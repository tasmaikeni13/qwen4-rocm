import torch

from qwen4_rocm.ops.quant_ops import nvfp4_pack_kv, nvfp4_unpack_kv


def test_nvfp4_pack_unpack_roundtrip_accuracy():
    torch.manual_seed(0)
    x = torch.randn(2, 2, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    packed = nvfp4_pack_kv(x)
    assert packed.dtype == torch.uint8
    assert packed.shape == (2, 2, 32, 256 // 2 + 256 // 16)
    ratio = (x.numel() * x.element_size()) / (packed.numel() * packed.element_size())
    assert ratio > 3.5  # 512 B BF16 -> 144 B NVFP4 = 3.556x compression

    recon = nvfp4_unpack_kv(packed, head_dim=256, dtype=torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(x.float().flatten(), recon.float().flatten(), dim=0)
    assert cos.item() > 0.985
