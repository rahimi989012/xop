import torch
import torch.nn as nn
import torch.nn.functional as F


class PyramidKVCacheManager:
    def __init__(self, num_layers, base_budget=1024, min_budget=128, window_size=32):
        self.num_layers = num_layers
        self.base_budget = base_budget
        self.min_budget = min_budget
        self.window_size = window_size
        self.layer_budgets = self._compute_budgets()

    def _compute_budgets(self):
        budgets = []
        for l in range(self.num_layers):
            ratio = (self.num_layers - 1 - l) / max(self.num_layers - 1, 1)
            b = int(self.min_budget + (self.base_budget - self.min_budget) * ratio)
            budgets.append(max(b, self.window_size + 4))
        return budgets

    def get_budget(self, layer_idx):
        if layer_idx < len(self.layer_budgets):
            return self.layer_budgets[layer_idx]
        return self.min_budget

    def prune_layer_kv(self, layer_idx, k, v, attn_scores=None):
        seq_len = k.size(-2)
        budget = self.get_budget(layer_idx)
        if seq_len <= budget:
            return k, v

        init_keep = 8
        recent_keep = self.window_size
        middle_budget = budget - init_keep - recent_keep
        if middle_budget <= 0:
            indices = torch.cat([
                torch.arange(init_keep, device=k.device),
                torch.arange(seq_len - recent_keep, seq_len, device=k.device)
            ])
            indices = indices[:budget]
        else:
            mid_start = init_keep
            mid_end = seq_len - recent_keep
            if attn_scores is not None and mid_end > mid_start:
                if attn_scores.dim() == 4:
                    score = attn_scores.mean(dim=(0, 1, 2))
                elif attn_scores.dim() == 3:
                    score = attn_scores.mean(dim=(0, 1))
                else:
                    score = attn_scores
                mid_scores = score[mid_start:mid_end]
                top_mid = torch.topk(mid_scores, min(middle_budget, mid_scores.size(0)), largest=True).indices + mid_start
                top_mid, _ = torch.sort(top_mid)
            else:
                step = (mid_end - mid_start) / max(middle_budget, 1)
                top_mid = torch.tensor([int(mid_start + i * step) for i in range(middle_budget)], device=k.device)
            indices = torch.cat([
                torch.arange(init_keep, device=k.device),
                top_mid,
                torch.arange(mid_end, seq_len, device=k.device)
            ])

        indices = torch.unique(indices)
        indices, _ = torch.sort(indices)
        k_pruned = k.index_select(-2, indices)
        v_pruned = v.index_select(-2, indices)
        return k_pruned, v_pruned


class KIVIQuantizedKVCache:
    def __init__(self, bits=2):
        self.bits = bits
        self.levels = 2 ** bits
        self.k_packed = None
        self.v_packed = None
        self.k_scales = None
        self.k_mins = None
        self.v_scales = None
        self.v_mins = None
        self.orig_shape = None

    def quantize_and_pack(self, k, v):
        self.orig_shape = (k.shape, v.shape)
        orig_dtype = k.dtype
        device = k.device

        k_min = k.min(dim=-2, keepdim=True).values
        k_max = k.max(dim=-2, keepdim=True).values
        k_scale = (k_max - k_min) / float(self.levels - 1)
        k_scale = torch.clamp(k_scale, min=1e-8)
        k_q = torch.clamp(torch.round((k - k_min) / k_scale), 0, self.levels - 1).to(torch.uint8)

        v_min = v.min(dim=-1, keepdim=True).values
        v_max = v.max(dim=-1, keepdim=True).values
        v_scale = (v_max - v_min) / float(self.levels - 1)
        v_scale = torch.clamp(v_scale, min=1e-8)
        v_q = torch.clamp(torch.round((v - v_min) / v_scale), 0, self.levels - 1).to(torch.uint8)

        self.k_scales = k_scale
        self.k_mins = k_min
        self.v_scales = v_scale
        self.v_mins = v_min

        if self.bits == 2:
            self.k_packed = self._pack_2bit(k_q)
            self.v_packed = self._pack_2bit(v_q)
        else:
            self.k_packed = k_q
            self.v_packed = v_q

    def _pack_2bit(self, t):
        last_dim = t.size(-1)
        pad = (4 - (last_dim % 4)) % 4
        if pad > 0:
            t = F.pad(t, (0, pad), value=0)
        t0 = t[..., 0::4]
        t1 = t[..., 1::4] << 2
        t2 = t[..., 2::4] << 4
        t3 = t[..., 3::4] << 6
        packed = t0 | t1 | t2 | t3
        return packed

    def _unpack_2bit(self, packed, orig_dim):
        t0 = packed & 0x03
        t1 = (packed >> 2) & 0x03
        t2 = (packed >> 4) & 0x03
        t3 = (packed >> 6) & 0x03
        stacked = torch.stack([t0, t1, t2, t3], dim=-1)
        unpacked = stacked.view(*packed.shape[:-1], -1)[..., :orig_dim]
        return unpacked

    def dequantize(self, target_dtype=torch.bfloat16):
        k_shape, v_shape = self.orig_shape
        if self.bits == 2:
            k_unpacked = self._unpack_2bit(self.k_packed, k_shape[-1]).to(target_dtype)
            v_unpacked = self._unpack_2bit(self.v_packed, v_shape[-1]).to(target_dtype)
        else:
            k_unpacked = self.k_packed.to(target_dtype)
            v_unpacked = self.v_packed.to(target_dtype)

        k = k_unpacked * self.k_scales.to(target_dtype) + self.k_mins.to(target_dtype)
        v = v_unpacked * self.v_scales.to(target_dtype) + self.v_mins.to(target_dtype)
        return k, v

    def memory_bytes(self):
        total = 0
        for tensor in (self.k_packed, self.v_packed, self.k_scales, self.k_mins, self.v_scales, self.v_mins):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total


class SnapKVEvictor:
    def __init__(self, observation_window=32, target_compression_ratio=0.4, anchor_tokens=16):
        self.observation_window = observation_window
        self.target_compression_ratio = target_compression_ratio
        self.anchor_tokens = anchor_tokens

    def select_indices(self, attn_weights, seq_len):
        keep_total = max(int(seq_len * self.target_compression_ratio), self.anchor_tokens + self.observation_window)
        if seq_len <= keep_total:
            return torch.arange(seq_len, device=attn_weights.device)

        device = attn_weights.device
        if attn_weights.dim() == 4:
            obs = attn_weights[..., -self.observation_window:, :]
            pooled = obs.mean(dim=(0, 1, 2))
        elif attn_weights.dim() == 3:
            obs = attn_weights[..., -self.observation_window:, :]
            pooled = obs.mean(dim=(0, 1))
        else:
            pooled = attn_weights.mean(dim=0)

        mid_start = self.anchor_tokens
        mid_end = seq_len - self.observation_window
        mid_budget = keep_total - self.anchor_tokens - self.observation_window

        if mid_end > mid_start and mid_budget > 0:
            mid_scores = pooled[mid_start:mid_end]
            k_sel = min(mid_budget, mid_scores.size(0))
            top_mid = torch.topk(mid_scores, k_sel, largest=True).indices + mid_start
        else:
            top_mid = torch.empty(0, dtype=torch.long, device=device)

        anchors = torch.arange(0, self.anchor_tokens, device=device)
        recent = torch.arange(seq_len - self.observation_window, seq_len, device=device)
        chosen = torch.cat([anchors, top_mid, recent])
        chosen = torch.unique(chosen)
        chosen, _ = torch.sort(chosen)
        return chosen

    def compress_kv(self, k, v, attn_weights):
        seq_len = k.size(-2)
        indices = self.select_indices(attn_weights, seq_len)
        k_comp = k.index_select(-2, indices)
        v_comp = v.index_select(-2, indices)
        return k_comp, v_comp, indices
