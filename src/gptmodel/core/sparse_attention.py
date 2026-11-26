import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NativeSparseAttention(nn.Module):
    def __init__(self, embed_size, heads, block_size=16, top_k_blocks=4, window_size=32):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks
        self.window_size = window_size

        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)

        self.gate_proj = nn.Linear(embed_size, 3)

    def forward(self, x, mask=None, past_kv=None):
        B, T, C = x.shape
        H = self.heads
        D = self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)
        total_T = k.size(2)

        scale = 1.0 / math.sqrt(D)

        win = min(self.window_size, total_T)
        k_local = k[:, :, -win:, :]
        v_local = v[:, :, -win:, :]
        scores_local = torch.matmul(q, k_local.transpose(-2, -1)) * scale
        if total_T > win:
            q_pos = torch.arange(total_T - T, total_T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_T - win, total_T, device=x.device).unsqueeze(0)
            local_causal = q_pos >= k_pos
            scores_local = scores_local.masked_fill(~local_causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        else:
            causal_mask = torch.tril(torch.ones(T, total_T, device=x.device, dtype=torch.bool))
            scores_local = scores_local.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_local = F.softmax(scores_local, dim=-1)
        out_local = torch.matmul(attn_local, v_local)

        pad_len = (self.block_size - (total_T % self.block_size)) % self.block_size
        if pad_len > 0:
            k_padded = F.pad(k, (0, 0, 0, pad_len), value=0.0)
            v_padded = F.pad(v, (0, 0, 0, pad_len), value=0.0)
        else:
            k_padded = k
            v_padded = v
        num_blocks = k_padded.size(2) // self.block_size

        k_blocks = k_padded.view(B, H, num_blocks, self.block_size, D)
        v_blocks = v_padded.view(B, H, num_blocks, self.block_size, D)
        k_coarse = k_blocks.mean(dim=3)
        v_coarse = v_blocks.mean(dim=3)

        scores_coarse = torch.matmul(q, k_coarse.transpose(-2, -1)) * scale
        attn_coarse = F.softmax(scores_coarse, dim=-1)
        out_coarse = torch.matmul(attn_coarse, v_coarse)

        k_sel = min(self.top_k_blocks, num_blocks)
        top_block_indices = torch.topk(scores_coarse.mean(dim=2), k=k_sel, dim=-1).indices

        gather_idx = top_block_indices.unsqueeze(-1).unsqueeze(-1).expand(B, H, k_sel, self.block_size, D)
        k_fine_blocks = torch.gather(k_blocks, dim=2, index=gather_idx)
        v_fine_blocks = torch.gather(v_blocks, dim=2, index=gather_idx)
        k_fine = k_fine_blocks.view(B, H, k_sel * self.block_size, D)
        v_fine = v_fine_blocks.view(B, H, k_sel * self.block_size, D)

        scores_fine = torch.matmul(q, k_fine.transpose(-2, -1)) * scale
        attn_fine = F.softmax(scores_fine, dim=-1)
        out_fine = torch.matmul(attn_fine, v_fine)

        gates = F.softmax(self.gate_proj(x), dim=-1)
        g_local = gates[..., 0].unsqueeze(1).unsqueeze(-1)
        g_coarse = gates[..., 1].unsqueeze(1).unsqueeze(-1)
        g_fine = gates[..., 2].unsqueeze(1).unsqueeze(-1)

        fused = g_local * out_local + g_coarse * out_coarse + g_fine * out_fine
        fused = fused.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(fused)
        return out, present_kv


class InfiniAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.beta = nn.Parameter(torch.zeros(heads))

    def _elu_plus_one(self, x):
        return F.elu(x) + 1.0

    def forward(self, x, memory=None):
        B, T, C = x.shape
        H = self.heads
        D = self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        scale = 1.0 / math.sqrt(D)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn_dot = F.softmax(scores, dim=-1)
        out_dot = torch.matmul(attn_dot, v)

        k_sigma = self._elu_plus_one(k)
        q_sigma = self._elu_plus_one(q)

        if memory is None:
            mem_M = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
            mem_z = torch.zeros(B, H, D, 1, device=x.device, dtype=x.dtype)
        else:
            mem_M, mem_z = memory

        num = torch.matmul(q_sigma, mem_M)
        den = torch.matmul(q_sigma, mem_z) + 1e-6
        out_mem = num / den

        delta_M = torch.matmul(k_sigma.transpose(-2, -1), v)
        delta_z = k_sigma.sum(dim=-2, keepdim=True).transpose(-2, -1)
        new_M = mem_M + delta_M
        new_z = mem_z + delta_z
        new_memory = (new_M, new_z)

        gate = torch.sigmoid(self.beta).view(1, H, 1, 1)
        fused = gate * out_dot + (1.0 - gate) * out_mem
        fused = fused.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(fused)
        return out, new_memory
