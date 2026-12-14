"""Mixture-of-Experts (256 routed top-8 + 1 sigmoid-gated shared expert) for Qwen4."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Qwen4TextConfig


class Qwen4MLP(nn.Module):
    """SwiGLU MLP used as the shared expert in every Qwen4 MoE layer."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4TopKRouter(nn.Module):
    """Softmax-then-topk router with optional probability renormalization."""

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_size = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size))
        nn.init.normal_(self.weight, mean=0.0, std=config.initializer_range)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_size)
        router_logits = F.linear(flat, self.weight)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_weights, top_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        return router_logits, top_weights.to(router_logits.dtype), top_indices


class Qwen4Experts(nn.Module):
    """Batched 3D routed expert weights (gate_up_proj + down_proj) with active-expert dispatch."""

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_size, self.hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.intermediate_size)
        )
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=config.initializer_range)
        nn.init.normal_(self.down_proj, mean=0.0, std=config.initializer_range)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False)

        for entry in expert_hit:
            expert_idx = int(entry[0].item())
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            x_e = hidden_states[token_idx]
            gate, up = F.linear(x_e, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            h_e = F.silu(gate) * up
            out_e = F.linear(h_e, self.down_proj[expert_idx])
            out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
            final_states.index_add_(0, token_idx, out_e.to(final_states.dtype))

        return final_states


class Qwen4SparseMoeBlock(nn.Module):
    """256 routed (top-8) experts combined with a sigmoid-gated shared expert."""

    def __init__(self, config: Qwen4TextConfig) -> None:
        super().__init__()
        self.gate = Qwen4TopKRouter(config)
        self.experts = Qwen4Experts(config)
        self.shared_expert = Qwen4MLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_size = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_size)
        shared_out = self.shared_expert(flat)
        router_logits, routing_weights, selected_experts = self.gate(flat)
        routed_out = self.experts(flat, selected_experts, routing_weights)
        shared_gate = torch.sigmoid(self.shared_expert_gate(flat))
        out = (routed_out + shared_gate * shared_out).reshape(batch_size, seq_len, hidden_size)
        return out, router_logits


def compute_router_aux_loss(
    gate_logits: tuple[torch.Tensor, ...] | list[torch.Tensor] | None,
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Switch-Transformer load-balancing auxiliary loss matching Qwen4 HF reference."""
    if not gate_logits:
        return torch.tensor(0.0)
    device = gate_logits[0].device
    tokens_per_expert = torch.zeros(num_experts, dtype=torch.float32, device=device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=device)
    total_rows = 0.0

    flat_mask = (
        attention_mask.reshape(-1).to(device=device, dtype=torch.float32)
        if attention_mask is not None
        else None
    )

    for layer_gate in gate_logits:
        probs = F.softmax(layer_gate.to(device=device, dtype=torch.float32), dim=-1)
        _, selected = torch.topk(probs, top_k, dim=-1)
        if flat_mask is None:
            tokens_per_expert = tokens_per_expert + torch.histc(
                selected.reshape(-1).to(torch.int32), bins=num_experts, min=0, max=num_experts
            )
            router_prob_sum = router_prob_sum + probs.sum(dim=0)
            total_rows += probs.shape[0]
        else:
            tokens_per_expert = tokens_per_expert + torch.zeros(
                num_experts, dtype=torch.float32, device=device
            ).scatter_add_(0, selected.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (probs * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows += float(flat_mask.sum().item())

    f_i = tokens_per_expert / max(total_rows, 1.0)
    p_i = router_prob_sum / max(total_rows, 1.0)
    return torch.sum(f_i * p_i) * num_experts
