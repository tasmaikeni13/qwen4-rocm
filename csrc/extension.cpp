#include <torch/extension.h>

namespace qwen4_hip {

std::tuple<torch::Tensor, torch::Tensor> hc_grouped_rmsnorm_fwd(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    int64_t hc_count,
    int64_t hidden_size,
    double eps
);

std::tuple<torch::Tensor, torch::Tensor> hc_grouped_rmsnorm_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& inv_rms,
    int64_t hc_count,
    int64_t hidden_size
);

torch::Tensor hc_gate_mix_fwd(
    const torch::Tensor& x_normed,
    const torch::Tensor& gate_logits,
    int64_t hc_count,
    int64_t hidden_size
);

std::tuple<torch::Tensor, torch::Tensor> hc_gate_mix_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& x_normed,
    const torch::Tensor& gate_logits,
    int64_t hc_count,
    int64_t hidden_size
);

torch::Tensor hc_combine_fwd(
    const torch::Tensor& hyper_input,
    const torch::Tensor& block_output,
    const torch::Tensor& injection_weights
);

std::tuple<torch::Tensor, torch::Tensor> hc_combine_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& block_output,
    const torch::Tensor& injection_weights
);

torch::Tensor softmax_ce_fwd(
    const torch::Tensor& logits,
    const torch::Tensor& targets
);

torch::Tensor softmax_ce_grad_inplace(
    torch::Tensor logits,
    const torch::Tensor& targets,
    double scale
);

torch::Tensor qsa_indexer_scores_fwd(
    const torch::Tensor& q,
    const torch::Tensor& k_blocks,
    double scale
);

std::tuple<torch::Tensor, torch::Tensor> qsa_indexer_scores_bwd(
    const torch::Tensor& grad_scores,
    const torch::Tensor& q,
    const torch::Tensor& k_blocks,
    double scale
);

torch::Tensor nvfp4_pack_kv(const torch::Tensor& x);
torch::Tensor nvfp4_unpack_kv(const torch::Tensor& packed, int64_t head_dim);

}  // namespace qwen4_hip

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_grouped_rmsnorm_fwd", &qwen4_hip::hc_grouped_rmsnorm_fwd, "Fused HC grouped RMSNorm forward");
    m.def("hc_grouped_rmsnorm_bwd", &qwen4_hip::hc_grouped_rmsnorm_bwd, "Fused HC grouped RMSNorm backward");
    m.def("hc_gate_mix_fwd", &qwen4_hip::hc_gate_mix_fwd, "Fused HC gate mix forward");
    m.def("hc_gate_mix_bwd", &qwen4_hip::hc_gate_mix_bwd, "Fused HC gate mix backward");
    m.def("hc_combine_fwd", &qwen4_hip::hc_combine_fwd, "Fused HC residual combine forward");
    m.def("hc_combine_bwd", &qwen4_hip::hc_combine_bwd, "Fused HC residual combine backward");
    m.def("softmax_ce_fwd", &qwen4_hip::softmax_ce_fwd, "Online-softmax CE loss forward");
    m.def("softmax_ce_grad_inplace", &qwen4_hip::softmax_ce_grad_inplace, "In-place online-softmax CE gradient");
    m.def("qsa_indexer_scores_fwd", &qwen4_hip::qsa_indexer_scores_fwd, "Tiled QSA indexer ReLU-sum forward");
    m.def("qsa_indexer_scores_bwd", &qwen4_hip::qsa_indexer_scores_bwd, "Tiled QSA indexer ReLU-sum backward");
    m.def("nvfp4_pack_kv", &qwen4_hip::nvfp4_pack_kv, "NVFP4 block-16 KV pack");
    m.def("nvfp4_unpack_kv", &qwen4_hip::nvfp4_unpack_kv, "NVFP4 block-16 KV unpack");
}
