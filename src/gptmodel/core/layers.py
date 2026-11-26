import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossLayerAttentionManager:
    def __init__(self, num_layers, sharing_ratio=2):
        self.num_layers = num_layers
        self.sharing_ratio = max(1, sharing_ratio)

    def is_anchor(self, layer_idx):
        return (layer_idx % self.sharing_ratio) == 0

    def anchor_for(self, layer_idx):
        return (layer_idx // self.sharing_ratio) * self.sharing_ratio

    def num_active_kv_layers(self):
        return math.ceil(self.num_layers / self.sharing_ratio)


class CrossLayerAttention(nn.Module):
    def __init__(self, embed_size, heads, is_anchor=True):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.is_anchor = is_anchor

        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        if self.is_anchor:
            self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
            self.v_proj = nn.Linear(embed_size, embed_size, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)

    def forward(self, x, shared_kv=None, past_kv=None):
        B, T, C = x.shape
        H = self.heads
        D = self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)

        if self.is_anchor:
            k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
            v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)
            if past_kv is not None:
                past_k, past_v = past_kv
                k = torch.cat([past_k, k], dim=2)
                v = torch.cat([past_v, v], dim=2)
            computed_kv = (k, v)
        else:
            if shared_kv is None:
                raise ValueError("Follower CLA layer requires shared_kv from its anchor layer.")
            k, v = shared_kv
            computed_kv = shared_kv

        scale = 1.0 / math.sqrt(D)
        total_T = k.size(2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if T == total_T:
            causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        else:
            causal_mask = torch.ones(T, total_T, device=x.device, dtype=torch.bool)
            q_pos = torch.arange(total_T - T, total_T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_T, device=x.device).unsqueeze(0)
            causal_mask = q_pos >= k_pos
            scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return out, computed_kv


class YoCoCrossAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)

    def forward(self, x, global_kv):
        B, T, C = x.shape
        H = self.heads
        D = self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k_global, v_global = global_kv

        scale = 1.0 / math.sqrt(D)
        total_T = k_global.size(2)
        scores = torch.matmul(q, k_global.transpose(-2, -1)) * scale

        q_pos = torch.arange(total_T - T, total_T, device=x.device).unsqueeze(1)
        k_pos = torch.arange(total_T, device=x.device).unsqueeze(0)
        causal_mask = q_pos >= k_pos
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_global)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class YoCoSelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)

    def forward(self, x):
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
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class YoCoDecoderStack(nn.Module):
    def __init__(self, num_layers, embed_size, heads, mlp_hidden_size=None, window_size=64):
        super().__init__()
        self.num_layers = num_layers
        self.num_self_layers = num_layers // 2
        self.num_cross_layers = num_layers - self.num_self_layers
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.window_size = window_size
        mlp_dim = mlp_hidden_size or (embed_size * 4)

        self.self_layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.RMSNorm(embed_size),
                "attn": YoCoSelfAttention(embed_size, heads),
                "norm2": nn.RMSNorm(embed_size),
                "mlp": nn.Sequential(
                    nn.Linear(embed_size, mlp_dim),
                    nn.SiLU(),
                    nn.Linear(mlp_dim, embed_size),
                )
            })
            for _ in range(self.num_self_layers)
        ])

        self.global_k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.global_v_proj = nn.Linear(embed_size, embed_size, bias=False)

        self.cross_layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.RMSNorm(embed_size),
                "cross_attn": YoCoCrossAttention(embed_size, heads),
                "norm2": nn.RMSNorm(embed_size),
                "mlp": nn.Sequential(
                    nn.Linear(embed_size, mlp_dim),
                    nn.SiLU(),
                    nn.Linear(mlp_dim, embed_size),
                )
            })
            for _ in range(self.num_cross_layers)
        ])

    def forward(self, x, global_kv=None):
        B, T, C = x.shape
        H = self.heads
        D = self.head_dim

        for layer in self.self_layers:
            normed = layer["norm1"](x)
            attn_out = layer["attn"](normed)
            x = x + attn_out
            x = x + layer["mlp"](layer["norm2"](x))

        if global_kv is None:
            k_g = self.global_k_proj(x).view(B, T, H, D).transpose(1, 2)
            v_g = self.global_v_proj(x).view(B, T, H, D).transpose(1, 2)
            global_kv = (k_g, v_g)
        else:
            prev_k, prev_v = global_kv
            k_new = self.global_k_proj(x).view(B, T, H, D).transpose(1, 2)
            v_new = self.global_v_proj(x).view(B, T, H, D).transpose(1, 2)
            global_kv = (torch.cat([prev_k, k_new], dim=2), torch.cat([prev_v, v_new], dim=2))

        for layer in self.cross_layers:
            normed = layer["norm1"](x)
            attn_out = layer["cross_attn"](normed, global_kv)
            x = x + attn_out
            x = x + layer["mlp"](layer["norm2"](x))

        return x, global_kv
