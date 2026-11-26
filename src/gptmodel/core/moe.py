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
        bias_update: bool = False,
        bias_lr: float = 0.001,
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_update = bias_update
        self.bias_lr = bias_lr

        self.gate = nn.Linear(embed_size, num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(num_experts))

        self.experts = nn.ModuleList(
            [SwiGLU(embed_size, hidden_dim) for _ in range(num_experts)]
        )

        self.last_gate_probs = None

    def forward(self, x):
        orig_shape = x.shape

        x_flat = x.reshape(-1, x.size(-1))

        gate_logits = self.gate(x_flat) + self.router_bias.to(x_flat.device)

        gate_probs = F.softmax(gate_logits, dim=-1)

        self.last_gate_probs = gate_probs

        top_k_weights, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)

        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        if self.training and self.bias_update:
            with torch.no_grad():
                counts = torch.bincount(top_k_indices.view(-1), minlength=self.num_experts).float()
                target_count = (x_flat.size(0) * self.top_k) / float(self.num_experts)
                delta = target_count - counts
                self.router_bias.add_(self.bias_lr * torch.sign(delta))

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
        if self.bias_update:
            return torch.tensor(0.0, device=self.gate.weight.device)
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


class DeepSeekMoE(nn.Module):
    def __init__(
        self,
        embed_size: int,
        hidden_dim: int,
        num_shared_experts: int = 1,
        num_routed_experts: int = 8,
        top_k: int = 2,
        bias_update: bool = True,
        bias_lr: float = 0.001,
    ):
        super().__init__()

        self.embed_size = embed_size
        self.hidden_dim = hidden_dim
        self.num_shared_experts = num_shared_experts
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k
        self.bias_update = bias_update
        self.bias_lr = bias_lr

        self.shared_experts = nn.ModuleList(
            [SwiGLU(embed_size, hidden_dim) for _ in range(num_shared_experts)]
        )

        self.routed_experts = nn.ModuleList(
            [SwiGLU(embed_size, hidden_dim) for _ in range(num_routed_experts)]
        )

        self.gate = nn.Linear(embed_size, num_routed_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(num_routed_experts))
        self.last_gate_probs = None

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1, x.size(-1))

        shared_out = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_out = shared_out + expert(x_flat)

        gate_logits = self.gate(x_flat) + self.router_bias.to(x_flat.device)
        gate_probs = F.softmax(gate_logits, dim=-1)
        self.last_gate_probs = gate_probs

        top_k_weights, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        if self.training and self.bias_update:
            with torch.no_grad():
                counts = torch.bincount(top_k_indices.view(-1), minlength=self.num_routed_experts).float()
                target_count = (x_flat.size(0) * self.top_k) / float(self.num_routed_experts)
                delta = target_count - counts
                self.router_bias.add_(self.bias_lr * torch.sign(delta))

        routed_out = torch.zeros_like(x_flat)
        for expert_idx in range(self.num_routed_experts):
            token_mask = (top_k_indices == expert_idx).any(dim=-1)
            if not token_mask.any():
                continue
            selected = x_flat[token_mask]
            expert_out = self.routed_experts[expert_idx](selected)
            slot_mask = (top_k_indices[token_mask] == expert_idx).float()
            weight = (top_k_weights[token_mask] * slot_mask).sum(dim=-1, keepdim=True)
            routed_out[token_mask] = routed_out[token_mask] + expert_out * weight

        total_out = shared_out + routed_out
        return total_out.reshape(orig_shape)

    def load_balancing_loss(self):
        if self.bias_update or self.last_gate_probs is None:
            return torch.tensor(0.0, device=self.gate.weight.device)
        gate_probs = self.last_gate_probs
        top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1).indices
        dispatch_fraction = torch.zeros(self.num_routed_experts, device=gate_probs.device)
        for expert_idx in range(self.num_routed_experts):
            dispatch_fraction[expert_idx] = (top_k_indices == expert_idx).any(dim=-1).float().mean()
        importance_fraction = gate_probs.mean(dim=0)
        return self.num_routed_experts * (dispatch_fraction * importance_fraction).sum()
