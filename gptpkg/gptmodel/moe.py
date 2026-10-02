import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import SwiGLU


class MoEFeedForward(nn.Module):
    def __init__(
        self,
        embed_size: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k

        self.gate = nn.Linear(embed_size, num_experts, bias=False)

        self.experts = nn.ModuleList(
            [SwiGLU(embed_size, hidden_dim) for _ in range(num_experts)]
        )

        self.last_gate_probs = None

    def forward(self, x):
        orig_shape = x.shape

        x_flat = x.reshape(-1, x.size(-1))

        gate_logits = self.gate(x_flat)

        gate_probs = F.softmax(gate_logits, dim=-1)

        self.last_gate_probs = gate_probs

        top_k_weights, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)

        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(x_flat)

        for expert_idx in range(self.num_experts):
            token_mask = (top_k_indices == expert_idx).any(dim=-1)

            if not token_mask.any():
                continue

            selected = x_flat[token_mask]

            expert_out = self.experts[expert_idx](selected)

            slot_mask = (top_k_indices[token_mask] == expert_idx).float()

            weight = (top_k_weights[token_mask] * slot_mask).sum(dim=-1, keepdim=True)

            output[token_mask] = output[token_mask] + expert_out * weight

        return output.reshape(orig_shape)

    def load_balancing_loss(self):
        if self.last_gate_probs is None:
            return torch.tensor(0.0)

        gate_probs = self.last_gate_probs

        top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1).indices

        dispatch_fraction = torch.zeros(
            self.num_experts, device=gate_probs.device
        )

        for expert_idx in range(self.num_experts):
            dispatch_fraction[expert_idx] = (
                (top_k_indices == expert_idx).any(dim=-1).float().mean()
            )

        importance_fraction = gate_probs.mean(dim=0)

        return self.num_experts * (dispatch_fraction * importance_fraction).sum()
