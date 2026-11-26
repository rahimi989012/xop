import hashlib
import math
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShadowKVCacheManager:
    def __init__(self, rank=32, chunk_size=16, top_k_chunks=4):
        self.rank = rank
        self.chunk_size = chunk_size
        self.top_k_chunks = top_k_chunks
        self.pinned = torch.cuda.is_available()
        self.layers = {}

    def compress_and_offload(self, layer_idx, k, v):
        B, H, T, D = k.shape
        r = min(self.rank, D, T)
        k_2d = k.reshape(B * H, T, D).float()
        u, s, vh = torch.linalg.svd(k_2d, full_matrices=False)
        u_r = (u[:, :, :r] * s[:, :r].unsqueeze(1)).to(k.dtype).view(B, H, T, r)
        vh_r = vh[:, :r, :].to(k.dtype).view(B, H, r, D)

        v_cpu = v.detach().to("cpu")
        if self.pinned:
            v_cpu = v_cpu.pin_memory()

        self.layers[layer_idx] = {
            "k_u": u_r,
            "k_vh": vh_r,
            "v_cpu": v_cpu,
            "seq_len": T,
            "device": k.device,
        }

    def reconstruct_sparse_kv(self, layer_idx, q, recent_window=16):
        entry = self.layers[layer_idx]
        k_u = entry["k_u"]
        k_vh = entry["k_vh"]
        v_cpu = entry["v_cpu"]
        T = entry["seq_len"]
        device = entry["device"]
        B, H, q_len, D = q.shape

        k_approx = torch.matmul(k_u, k_vh)
        if T <= recent_window + self.chunk_size * self.top_k_chunks:
            v_gpu = v_cpu.to(device, non_blocking=self.pinned)
            return k_approx, v_gpu

        mid_end = T - recent_window
        num_chunks = mid_end // self.chunk_size
        if num_chunks <= 0:
            v_gpu = v_cpu.to(device, non_blocking=self.pinned)
            return k_approx, v_gpu

        q_last = q[:, :, -1:, :]
        k_mid = k_approx[:, :, : num_chunks * self.chunk_size, :].view(B, H, num_chunks, self.chunk_size, D)
        k_rep = k_mid.mean(dim=3)
        chunk_scores = torch.matmul(q_last, k_rep.transpose(-2, -1)).squeeze(2)
        k_sel = min(self.top_k_chunks, num_chunks)
        top_c = torch.topk(chunk_scores, k=k_sel, dim=-1).indices

        selected_positions = []
        base = torch.arange(self.chunk_size, device="cpu")
        top_cpu = top_c.reshape(-1).unique().cpu().tolist()
        for ci in top_cpu:
            selected_positions.append(ci * self.chunk_size + base)
        selected_positions.append(torch.arange(mid_end, T, device="cpu"))
        pos_idx = torch.unique(torch.cat(selected_positions))
        pos_idx, _ = torch.sort(pos_idx)

        k_out = k_approx.index_select(2, pos_idx.to(device))
        v_out = v_cpu.index_select(2, pos_idx).to(device, non_blocking=self.pinned)
        return k_out, v_out


class QuestPageSelector:
    def __init__(self, page_size=16, token_budget=64):
        self.page_size = page_size
        self.token_budget = token_budget

    def build_page_metadata(self, k):
        B, H, T, D = k.shape
        pad = (self.page_size - (T % self.page_size)) % self.page_size
        k_p = F.pad(k, (0, 0, 0, pad), value=0.0) if pad > 0 else k
        num_pages = k_p.size(2) // self.page_size
        pages = k_p.view(B, H, num_pages, self.page_size, D)
        k_min = pages.amin(dim=3)
        k_max = pages.amax(dim=3)
        return k_min, k_max, num_pages

    def select_kv(self, q, k, v):
        B, H, T, D = k.shape
        if T <= self.token_budget:
            return k, v

        k_min, k_max, num_pages = self.build_page_metadata(k)
        q_cur = q[:, :, -1:, :]
        q_pos = torch.clamp(q_cur, min=0.0)
        q_neg = torch.clamp(q_cur, max=0.0)
        upper_bound = (q_pos * k_max + q_neg * k_min).sum(dim=-1).squeeze(2)

        num_sel = max(1, min(num_pages, self.token_budget // self.page_size))
        top_pages = torch.topk(upper_bound, k=num_sel, dim=-1).indices
        top_pages, _ = torch.sort(top_pages, dim=-1)

        pad = (self.page_size - (T % self.page_size)) % self.page_size
        k_p = F.pad(k, (0, 0, 0, pad)) if pad > 0 else k
        v_p = F.pad(v, (0, 0, 0, pad)) if pad > 0 else v

        idx = top_pages.unsqueeze(-1).unsqueeze(-1).expand(B, H, num_sel, self.page_size, D)
        k_sel = torch.gather(k_p.view(B, H, num_pages, self.page_size, D), 2, idx).reshape(B, H, num_sel * self.page_size, D)
        v_sel = torch.gather(v_p.view(B, H, num_pages, self.page_size, D), 2, idx).reshape(B, H, num_sel * self.page_size, D)
        return k_sel[:, :, : min(k_sel.size(2), T), :], v_sel[:, :, : min(v_sel.size(2), T), :]


class MInferencePrefill:
    def __init__(self, vertical_size=16, slash_size=16, a_sink=4, a_window=32):
        self.vertical_size = vertical_size
        self.slash_size = slash_size
        self.a_sink = a_sink
        self.a_window = a_window

    def build_sparse_mask(self, q, k, pattern="a_shape"):
        B, H, T, D = q.shape
        kv_len = k.size(2)
        rows = torch.arange(T, device=q.device).unsqueeze(1)
        cols = torch.arange(kv_len, device=q.device).unsqueeze(0)
        causal = rows >= cols

        if pattern == "a_shape":
            sink = cols < self.a_sink
            win = (rows - cols) < self.a_window
            return (causal & (sink | win)).view(1, 1, T, kv_len).expand(B, H, T, kv_len)

        q_sample = q[:, :, -min(16, T):, :]
        scores = torch.matmul(q_sample, k.transpose(-2, -1)) / math.sqrt(D)
        v_scores = scores.mean(dim=2)
        top_v = torch.topk(v_scores, k=min(self.vertical_size, kv_len), dim=-1).indices
        vert_mask = torch.zeros((B, H, kv_len), dtype=torch.bool, device=q.device).scatter_(-1, top_v, True)
        vert_mask = vert_mask.unsqueeze(2).expand(B, H, T, kv_len)
        win_mask = ((rows - cols) < self.slash_size).view(1, 1, T, kv_len)
        return causal.view(1, 1, T, kv_len) & (vert_mask | win_mask)


class FlexPrefillAttention(nn.Module):
    def __init__(self, cdf_threshold=0.95, min_budget=32, block_size=16):
        super().__init__()
        self.cdf_threshold = cdf_threshold
        self.min_budget = min_budget
        self.block_size = block_size

    def js_divergence(self, p, q):
        m = 0.5 * (p + q)
        p_c = torch.clamp(p, min=1e-7)
        q_c = torch.clamp(q, min=1e-7)
        m_c = torch.clamp(m, min=1e-7)
        return 0.5 * ((p_c * (p_c.log() - m_c.log())).sum(dim=-1) + (q_c * (q_c.log() - m_c.log())).sum(dim=-1))

    def forward(self, q, k, v):
        B, H, T, D = q.shape
        scale = 1.0 / math.sqrt(D)
        if T <= self.min_budget:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

        pad = (self.block_size - (T % self.block_size)) % self.block_size
        q_p = F.pad(q, (0, 0, 0, pad)) if pad > 0 else q
        k_p = F.pad(k, (0, 0, 0, pad)) if pad > 0 else k
        num_blk = k_p.size(2) // self.block_size
        q_blk = q_p.view(B, H, num_blk, self.block_size, D).mean(dim=3)
        k_blk = k_p.view(B, H, num_blk, self.block_size, D).mean(dim=3)

        blk_scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale
        blk_causal = torch.tril(torch.ones(num_blk, num_blk, dtype=torch.bool, device=q.device))
        blk_scores = blk_scores.masked_fill(~blk_causal.view(1, 1, num_blk, num_blk), float("-inf"))
        blk_probs = F.softmax(blk_scores, dim=-1)

        sorted_p, sorted_idx = torch.sort(blk_probs, dim=-1, descending=True)
        keep_sorted = (torch.cumsum(sorted_p, dim=-1) - sorted_p) < self.cdf_threshold
        keep_sorted[..., 0] = True
        keep_blk = torch.zeros_like(keep_sorted).scatter_(-1, sorted_idx, keep_sorted)
        tok_mask = keep_blk.unsqueeze(3).unsqueeze(5).expand(B, H, num_blk, self.block_size, num_blk, self.block_size)
        tok_mask = tok_mask.reshape(B, H, num_blk * self.block_size, num_blk * self.block_size)[..., :T, :T]
        tok_causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device)).view(1, 1, T, T)

        full_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        full_scores = full_scores.masked_fill(~(tok_mask & tok_causal), float("-inf"))
        probs = F.softmax(full_scores, dim=-1)
        return torch.matmul(probs, v)


class MiniCacheManager:
    def __init__(self, outlier_ratio=0.05):
        self.outlier_ratio = outlier_ratio

    def _slurp_merge(self, t1, t2):
        n1 = torch.norm(t1.float(), dim=-1, keepdim=True)
        n2 = torch.norm(t2.float(), dim=-1, keepdim=True)
        d1 = t1.float() / torch.clamp(n1, min=1e-6)
        d2 = t2.float() / torch.clamp(n2, min=1e-6)
        sim = (d1 * d2).sum(dim=-1)
        num_outliers = max(1, int(sim.numel() * self.outlier_ratio))
        flat_sim = sim.reshape(-1)
        threshold = torch.kthvalue(flat_sim, min(num_outliers, flat_sim.numel())).values
        outlier_mask = sim <= threshold

        shared_dir = F.normalize(0.5 * (d1 + d2), dim=-1).to(t1.dtype)
        return {
            "shared_dir": shared_dir,
            "norm1": n1.to(t1.dtype),
            "norm2": n2.to(t1.dtype),
            "outlier_mask": outlier_mask,
            "outlier_1": t1[outlier_mask],
            "outlier_2": t2[outlier_mask],
            "shape": t1.shape,
        }

    def merge_layer_pair(self, k1, v1, k2, v2):
        return {
            "k": self._slurp_merge(k1, k2),
            "v": self._slurp_merge(v1, v2),
        }

    def _restore(self, pkg):
        shared_dir = pkg["shared_dir"].float()
        t1 = (shared_dir * pkg["norm1"].float()).to(pkg["outlier_1"].dtype)
        t2 = (shared_dir * pkg["norm2"].float()).to(pkg["outlier_2"].dtype)
        mask = pkg["outlier_mask"]
        t1[mask] = pkg["outlier_1"]
        t2[mask] = pkg["outlier_2"]
        return t1, t2

    def restore_layer_pair(self, merged):
        k1, k2 = self._restore(merged["k"])
        v1, v2 = self._restore(merged["v"])
        return (k1, v1), (k2, v2)


class ExpectedAttentionEvictor:
    def __init__(self, sink_tokens=4, window_size=32, budget=128):
        self.sink_tokens = sink_tokens
        self.window_size = window_size
        self.budget = budget

    def score_tokens(self, q_recent, k):
        D = k.size(-1)
        q_mean = q_recent.float().mean(dim=2, keepdim=True)
        q_cov = q_recent.float().var(dim=2, unbiased=False).mean(dim=-1, keepdim=True)
        expected_logit = torch.matmul(q_mean, k.float().transpose(-2, -1)).squeeze(2) / math.sqrt(D)
        uncertainty_bonus = 0.5 * (k.float().pow(2).sum(dim=-1) / float(D)) * q_cov
        return (expected_logit + uncertainty_bonus).mean(dim=(0, 1))

    def evict(self, q_recent, k, v):
        T = k.size(2)
        if T <= self.budget:
            return k, v
        init_k = min(self.sink_tokens, self.budget)
        rec_k = min(self.window_size, max(0, self.budget - init_k))
        mid_budget = max(0, self.budget - init_k - rec_k)
        mid_start = init_k
        mid_end = T - rec_k

        indices = [torch.arange(init_k, device=k.device)]
        if mid_budget > 0 and mid_end > mid_start:
            scores = self.score_tokens(q_recent, k)
            mid_scores = scores[mid_start:mid_end]
            top_mid = torch.topk(mid_scores, k=min(mid_budget, mid_scores.numel())).indices + mid_start
            indices.append(torch.sort(top_mid).values)
        if rec_k > 0:
            indices.append(torch.arange(mid_end, T, device=k.device))

        keep = torch.unique(torch.cat(indices))
        keep, _ = torch.sort(keep)
        return k.index_select(2, keep), v.index_select(2, keep)


class PagedEvictionManager:
    def __init__(self, page_size=16, max_pages=16):
        self.page_size = page_size
        self.max_pages = max_pages

    def evict_pages(self, k, v, q_recent):
        B, H, T, D = k.shape
        num_pages = T // self.page_size
        if num_pages <= self.max_pages or num_pages < 3:
            return k, v
        evictor = ExpectedAttentionEvictor(sink_tokens=0, window_size=0, budget=T)
        tok_scores = evictor.score_tokens(q_recent, k[:, :, : num_pages * self.page_size, :])
        page_scores = tok_scores.view(num_pages, self.page_size).mean(dim=1)
        page_scores[0] = float("inf")
        page_scores[-1] = float("inf")
        keep_pages = torch.topk(page_scores, k=self.max_pages).indices
        keep_pages, _ = torch.sort(keep_pages)
        tok_idx = torch.cat([torch.arange(p * self.page_size, (p + 1) * self.page_size, device=k.device) for p in keep_pages])
        if T > num_pages * self.page_size:
            tok_idx = torch.cat([tok_idx, torch.arange(num_pages * self.page_size, T, device=k.device)])
        return k.index_select(2, tok_idx), v.index_select(2, tok_idx)


class DMCAccumulator(nn.Module):
    def __init__(self, embed_size, kv_heads):
        super().__init__()
        self.kv_heads = kv_heads
        self.alpha_proj = nn.Linear(embed_size, kv_heads, bias=True)
        self.omega_proj = nn.Linear(embed_size, kv_heads, bias=True)

    def forward(self, x, past_k, past_v, new_k, new_v, tau=1.0):
        B, T, _ = x.shape
        alpha_logits = self.alpha_proj(x).transpose(1, 2)
        if self.training:
            alpha = torch.sigmoid(alpha_logits / max(tau, 1e-4))
        else:
            alpha = (alpha_logits > 0.0).to(new_k.dtype)
        omega = torch.sigmoid(self.omega_proj(x).transpose(1, 2)).unsqueeze(-1)

        if past_k is None or past_k.size(2) == 0:
            return new_k, new_v, alpha

        cur_k = past_k.clone()
        cur_v = past_v.clone()
        for t in range(T):
            kt = new_k[:, :, t : t + 1, :]
            vt = new_v[:, :, t : t + 1, :]
            a_t = alpha[:, :, t].view(B, self.kv_heads, 1, 1)
            w_t = omega[:, :, t : t + 1, :]
            merged_k = cur_k[:, :, -1:, :] * (1.0 - w_t) + kt * w_t
            merged_v = cur_v[:, :, -1:, :] * (1.0 - w_t) + vt * w_t
            appended_k = torch.cat([cur_k, kt], dim=2)
            appended_v = torch.cat([cur_v, vt], dim=2)
            if self.training:
                cur_k[:, :, -1:, :] = a_t * cur_k[:, :, -1:, :] + (1.0 - a_t) * merged_k
                cur_v[:, :, -1:, :] = a_t * cur_v[:, :, -1:, :] + (1.0 - a_t) * merged_v
                cur_k = torch.cat([cur_k, a_t * kt], dim=2)
                cur_v = torch.cat([cur_v, a_t * vt], dim=2)
            else:
                if a_t.mean().item() >= 0.5:
                    cur_k, cur_v = appended_k, appended_v
                else:
                    cur_k[:, :, -1:, :] = merged_k
                    cur_v[:, :, -1:, :] = merged_v

        return cur_k, cur_v, alpha


class LMCacheTieredStore:
    def __init__(self, chunk_size=64, max_ram_chunks=64, disk_dir=None):
        self.chunk_size = chunk_size
        self.max_ram_chunks = max_ram_chunks
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.ram_chunks = OrderedDict()
        self.disk_keys = set()
        self.stats = {"ram_hits": 0, "disk_hits": 0, "misses": 0}

    def _chunk_hash(self, token_chunk, prev_hash=""):
        raw = prev_hash.encode("utf-8") + b":" + ",".join(str(t) for t in token_chunk).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def put_sequence(self, token_ids, past_keys, past_values):
        T = len(token_ids)
        prev_h = ""
        for start in range(0, T, self.chunk_size):
            end = min(start + self.chunk_size, T)
            if end - start < self.chunk_size:
                break
            chunk_toks = token_ids[start:end]
            h = self._chunk_hash(chunk_toks, prev_h)
            prev_h = h
            k_slice = [k[:, :, start:end, :].detach().cpu() for k in past_keys]
            v_slice = [v[:, :, start:end, :].detach().cpu() for v in past_values]
            self.ram_chunks[h] = (k_slice, v_slice)
            self.ram_chunks.move_to_end(h)
            if len(self.ram_chunks) > self.max_ram_chunks:
                old_h, old_kv = self.ram_chunks.popitem(last=False)
                if self.disk_dir is not None:
                    torch.save(old_kv, self.disk_dir / f"{old_h}.pt")
                    self.disk_keys.add(old_h)

    def get_prefix(self, token_ids, device="cpu"):
        T = len(token_ids)
        prev_h = ""
        matched_keys = None
        matched_vals = None
        matched_tokens = 0

        for start in range(0, T, self.chunk_size):
            end = min(start + self.chunk_size, T)
            if end - start < self.chunk_size:
                break
            h = self._chunk_hash(token_ids[start:end], prev_h)
            prev_h = h
            kv = None
            if h in self.ram_chunks:
                kv = self.ram_chunks[h]
                self.ram_chunks.move_to_end(h)
                self.stats["ram_hits"] += 1
            elif self.disk_dir is not None and h in self.disk_keys:
                p = self.disk_dir / f"{h}.pt"
                if p.exists():
                    kv = torch.load(p, map_location="cpu")
                    self.ram_chunks[h] = kv
                    self.stats["disk_hits"] += 1
            if kv is None:
                self.stats["misses"] += 1
                break
            ks, vs = kv
            if matched_keys is None:
                matched_keys = [k.to(device) for k in ks]
                matched_vals = [v.to(device) for v in vs]
            else:
                matched_keys = [torch.cat([mk, k.to(device)], dim=2) for mk, k in zip(matched_keys, ks)]
                matched_vals = [torch.cat([mv, v.to(device)], dim=2) for mv, v in zip(matched_vals, vs)]
            matched_tokens = end

        return matched_tokens, matched_keys, matched_vals


class RingAttentionContext:
    def __init__(self, num_shards=2):
        self.num_shards = max(1, num_shards)

    def forward_sharded(self, q, k, v, causal=True):
        B, H, T, D = q.shape
        shard_size = math.ceil(T / self.num_shards)
        q_shards = torch.split(q, shard_size, dim=2)
        k_shards = torch.split(k, shard_size, dim=2)
        v_shards = torch.split(v, shard_size, dim=2)

        scale = 1.0 / math.sqrt(D)
        out_shards = []
        for qi, q_s in enumerate(q_shards):
            acc_p = None
            acc_m = None
            acc_l = None
            for ki in range(len(k_shards)):
                if causal and ki > qi:
                    continue
                k_s = k_shards[ki]
                v_s = v_shards[ki]
                scores = torch.matmul(q_s, k_s.transpose(-2, -1)) * scale
                if causal and ki == qi:
                    m_c = torch.tril(torch.ones(q_s.size(2), k_s.size(2), dtype=torch.bool, device=q.device))
                    scores = scores.masked_fill(~m_c.unsqueeze(0).unsqueeze(0), float("-inf"))
                cur_m = scores.amax(dim=-1, keepdim=True)
                exp_s = torch.exp(scores - cur_m)
                cur_l = exp_s.sum(dim=-1, keepdim=True)
                cur_p = torch.matmul(exp_s, v_s)

                if acc_m is None:
                    acc_m, acc_l, acc_p = cur_m, cur_l, cur_p
                else:
                    new_m = torch.maximum(acc_m, cur_m)
                    a1 = torch.exp(acc_m - new_m)
                    a2 = torch.exp(cur_m - new_m)
                    acc_p = acc_p * a1 + cur_p * a2
                    acc_l = acc_l * a1 + cur_l * a2
                    acc_m = new_m
            out_shards.append(acc_p / torch.clamp(acc_l, min=1e-8))
        return torch.cat(out_shards, dim=2)
