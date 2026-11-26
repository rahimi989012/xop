import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import sageattention as _sage_ext
except ImportError:
    _sage_ext = None

try:
    import flash_attn as _fa_ext
except ImportError:
    _fa_ext = None

try:
    import flash_mla as _fmla_ext
except ImportError:
    _fmla_ext = None

try:
    import deep_gemm as _dgemm_ext
except ImportError:
    _dgemm_ext = None


def _smooth_quantize_per_block(t, bits=8):
    qmax = float((1 << (bits - 1)) - 1)
    t_f = t.float()
    smooth = t_f.mean(dim=-2, keepdim=True)
    centered = t_f - smooth
    scale = torch.clamp(centered.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-6)
    q = torch.clamp(torch.round(centered / scale), -qmax, qmax)
    return (q * scale + smooth).to(t.dtype)


def _apply_attn_mask(scores, mask=None, is_causal=False, q_len=0, kv_len=0, past_offset=0):
    if mask is not None:
        if mask.dtype == torch.bool:
            return scores.masked_fill(~mask[..., :q_len, :kv_len], float("-inf"))
        return scores + mask[..., :q_len, :kv_len]
    if is_causal and q_len > 1:
        q_pos = past_offset + torch.arange(q_len, device=scores.device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=scores.device).unsqueeze(0)
        allowed = q_pos >= k_pos
        return scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
    return scores


def attn_kernel_forward(
    q,
    k,
    v,
    mask=None,
    dropout_p=0.0,
    is_causal=False,
    backend="sdpa",
    sparge_cdf_threshold=0.92,
    block_size=16,
):
    B, H, Q_len, D = q.shape
    KV_len = k.size(2)
    scale = 1.0 / math.sqrt(D)

    if backend == "sage":
        if _sage_ext is not None and hasattr(_sage_ext, "sageattn") and mask is None and q.is_cuda:
            return _sage_ext.sageattn(q, k, v, is_causal=is_causal)
        q_q = _smooth_quantize_per_block(q, bits=4 if D >= 64 else 8)
        k_q = _smooth_quantize_per_block(k, bits=8)
        v_q = _smooth_quantize_per_block(v, bits=8)
        scores = torch.matmul(q_q.float(), k_q.float().transpose(-2, -1)) * scale
        scores = _apply_attn_mask(scores, mask=mask, is_causal=is_causal, q_len=Q_len, kv_len=KV_len)
        probs = F.softmax(scores, dim=-1).to(v_q.dtype)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p)
        return torch.matmul(probs, v_q)

    if backend == "sparge":
        q_q = _smooth_quantize_per_block(q, bits=8)
        k_q = _smooth_quantize_per_block(k, bits=8)
        v_q = _smooth_quantize_per_block(v, bits=8)
        if KV_len <= block_size * 2:
            scores = torch.matmul(q_q.float(), k_q.float().transpose(-2, -1)) * scale
            scores = _apply_attn_mask(scores, mask=mask, is_causal=is_causal, q_len=Q_len, kv_len=KV_len)
            probs = F.softmax(scores, dim=-1).to(v_q.dtype)
            return torch.matmul(probs, v_q)

        pad = (block_size - (KV_len % block_size)) % block_size
        k_p = F.pad(k_q, (0, 0, 0, pad)) if pad > 0 else k_q
        num_blk = k_p.size(2) // block_size
        k_mean = k_p.view(B, H, num_blk, block_size, D).mean(dim=3)
        coarse_scores = torch.matmul(q_q.float(), k_mean.float().transpose(-2, -1)) * scale
        coarse_probs = F.softmax(coarse_scores, dim=-1)
        sorted_p, sorted_idx = torch.sort(coarse_probs, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep_sorted = (cdf - sorted_p) < sparge_cdf_threshold
        keep_sorted[..., 0] = True
        keep_blk = torch.zeros_like(keep_sorted).scatter_(-1, sorted_idx, keep_sorted)
        tok_keep = keep_blk.unsqueeze(-1).expand(B, H, Q_len, num_blk, block_size).reshape(B, H, Q_len, num_blk * block_size)[..., :KV_len]
        scores = torch.matmul(q_q.float(), k_q.float().transpose(-2, -1)) * scale
        scores = _apply_attn_mask(scores, mask=mask, is_causal=is_causal, q_len=Q_len, kv_len=KV_len)
        scores = scores.masked_fill(~tok_keep, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(v_q.dtype)
        return torch.matmul(probs, v_q)

    if backend in ("fa3", "fa4"):
        if _fa_ext is not None and mask is None and q.is_cuda and hasattr(_fa_ext, "flash_attn_func"):
            return _fa_ext.flash_attn_func(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                dropout_p=dropout_p, causal=is_causal
            ).transpose(1, 2)
        if hasattr(torch.nn.attention, "sdpa_kernel") and q.is_cuda:
            backends = [torch.nn.attention.SDPBackend.FLASH_ATTENTION, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION, torch.nn.attention.SDPBackend.MATH]
            with torch.nn.attention.sdpa_kernel(backends):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal)


class GatedDeltaNetBlock(nn.Module):
    def __init__(self, embed_size, heads=4, expand_v=1):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.v_dim = self.head_dim * expand_v

        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size * expand_v, bias=False)
        self.alpha_proj = nn.Linear(embed_size, heads, bias=True)
        self.beta_proj = nn.Linear(embed_size, heads, bias=True)
        self.g_proj = nn.Linear(embed_size, embed_size * expand_v, bias=False)
        self.o_norm = nn.RMSNorm(self.v_dim)
        self.out_proj = nn.Linear(embed_size * expand_v, embed_size, bias=False)

    def forward(self, x, mask=None, past_key=None, past_value=None, is_causal=True, position_ids=None):
        B, T, C = x.shape
        H = self.heads
        Dk = self.head_dim
        Dv = self.v_dim

        q = F.normalize(self.q_proj(x).view(B, T, H, Dk), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, Dk), dim=-1)
        v = self.v_proj(x).view(B, T, H, Dv)

        alpha = torch.sigmoid(self.alpha_proj(x)).unsqueeze(-1).unsqueeze(-1)
        beta = torch.sigmoid(self.beta_proj(x)).unsqueeze(-1)

        if past_key is not None and past_key.shape == (B, H, Dv, Dk):
            state = past_key.float()
        else:
            state = torch.zeros((B, H, Dv, Dk), device=x.device, dtype=torch.float32)

        outputs = []
        for t in range(T):
            qt = q[:, t].float()
            kt = k[:, t].float()
            vt = v[:, t].float()
            at = alpha[:, t]
            bt = beta[:, t]

            state = state * at
            kv_pred = torch.matmul(state, kt.unsqueeze(-1)).squeeze(-1)
            delta = (vt - kv_pred) * bt
            state = state + torch.matmul(delta.unsqueeze(-1), kt.unsqueeze(-2))
            ot = torch.matmul(state, qt.unsqueeze(-1)).squeeze(-1)
            outputs.append(ot)

        out = torch.stack(outputs, dim=1).to(x.dtype)
        out = self.o_norm(out) * F.silu(self.g_proj(x).view(B, T, H, Dv))
        out = out.reshape(B, T, H * Dv)
        new_state = state.to(x.dtype)
        return self.out_proj(out), new_state, new_state


class LightningIndexer(nn.Module):
    def __init__(self, embed_size, indexer_dim=64, num_index_heads=4):
        super().__init__()
        self.num_index_heads = num_index_heads
        self.indexer_dim = indexer_dim
        self.wq = nn.Linear(embed_size, num_index_heads * indexer_dim, bias=False)
        self.wk = nn.Linear(embed_size, indexer_dim, bias=False)
        self.weights = nn.Linear(embed_size, num_index_heads, bias=False)

    def forward(self, q_in, k_in):
        B, Q_len, _ = q_in.shape
        KV_len = k_in.size(1)
        qi = self.wq(q_in).view(B, Q_len, self.num_index_heads, self.indexer_dim).transpose(1, 2)
        ki = self.wk(k_in).unsqueeze(1)
        raw = F.relu(torch.matmul(qi, ki.transpose(-2, -1)))
        w = self.weights(q_in).transpose(1, 2).unsqueeze(-1)
        return (raw * w).sum(dim=1)


class DeepSeekSparseAttention(nn.Module):
    def __init__(self, embed_size, heads, top_k_tokens=64, window_size=32, indexer_dim=32):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.top_k_tokens = top_k_tokens
        self.window_size = window_size

        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.indexer = LightningIndexer(embed_size, indexer_dim=indexer_dim, num_index_heads=min(4, heads))

    def forward(self, x, mask=None, past_key=None, past_value=None, is_causal=True, position_ids=None, cached_x=None):
        B, T, C = x.shape
        H = self.heads
        D = self.head_dim

        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        if past_key is not None:
            k = torch.cat([past_key, k], dim=2)
            v = torch.cat([past_value, v], dim=2)
        total_T = k.size(2)

        k_idx_src = k.transpose(1, 2).reshape(B, total_T, C)
        idx_scores = self.indexer(x, k_idx_src)
        past_offset = total_T - T
        if is_causal:
            q_pos = past_offset + torch.arange(T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_T, device=x.device).unsqueeze(0)
            idx_scores = idx_scores.masked_fill((q_pos < k_pos).unsqueeze(0), float("-inf"))

        k_sel = min(self.top_k_tokens, total_T)
        top_idx = torch.topk(idx_scores, k=k_sel, dim=-1).indices
        sel_mask = torch.zeros((B, T, total_T), dtype=torch.bool, device=x.device).scatter_(-1, top_idx, True)
        if self.window_size > 0:
            q_pos = past_offset + torch.arange(T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_T, device=x.device).unsqueeze(0)
            local = (q_pos >= k_pos) & (q_pos - k_pos < self.window_size)
            sel_mask = sel_mask | local.unsqueeze(0)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
        scores = scores.masked_fill(~sel_mask.unsqueeze(1), float("-inf"))
        scores = _apply_attn_mask(scores, mask=mask, is_causal=is_causal, q_len=T, kv_len=total_T, past_offset=past_offset)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), k, v


class TitansNeuralMemory(nn.Module):
    def __init__(self, embed_size, memory_dim=None, lr=0.05, momentum_decay=0.9, forget_decay=0.98):
        super().__init__()
        self.embed_size = embed_size
        self.memory_dim = memory_dim or embed_size
        self.base_lr = lr
        self.momentum_decay = momentum_decay
        self.forget_decay = forget_decay

        self.k_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.v_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.q_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.out_proj = nn.Linear(embed_size, embed_size, bias=False)

        self.eta_proj = nn.Linear(embed_size, 1, bias=True)
        self.alpha_proj = nn.Linear(embed_size, 1, bias=True)

        self.mem_w1 = nn.Parameter(torch.randn(self.memory_dim, embed_size) * (1.0 / math.sqrt(embed_size)))
        self.mem_w2 = nn.Parameter(torch.randn(embed_size, self.memory_dim) * (1.0 / math.sqrt(self.memory_dim)))

    def _mem_forward(self, inp, w1, w2):
        return F.linear(F.silu(F.linear(inp, w1)), w2)

    def forward(self, x, mask=None, past_key=None, past_value=None, is_causal=True, position_ids=None, update_memory=True):
        B, T, C = x.shape

        if past_key is not None and past_value is not None and isinstance(past_key, torch.Tensor) and past_key.shape == self.mem_w1.shape:
            w1 = past_key.clone()
            w2 = past_value.clone()
        else:
            w1 = self.mem_w1.detach().clone()
            w2 = self.mem_w2.detach().clone()

        m1 = torch.zeros_like(w1)
        m2 = torch.zeros_like(w2)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        eta = torch.sigmoid(self.eta_proj(x)).mean().item() * self.base_lr
        alpha = torch.sigmoid(self.alpha_proj(x)).mean().item() * self.forget_decay

        retrieved = self._mem_forward(q, w1, w2)

        if update_memory:
            with torch.enable_grad():
                w1_t = w1.detach().requires_grad_(True)
                w2_t = w2.detach().requires_grad_(True)
                pred = F.linear(F.silu(F.linear(k.detach(), w1_t)), w2_t)
                surprise_loss = F.mse_loss(pred, v.detach())
                g1, g2 = torch.autograd.grad(surprise_loss, (w1_t, w2_t), allow_unused=True)
                if g1 is not None and g2 is not None:
                    m1 = self.momentum_decay * m1 - eta * g1.detach()
                    m2 = self.momentum_decay * m2 - eta * g2.detach()
                    w1 = (1.0 - (1.0 - alpha) * 0.1) * w1 + m1
                    w2 = (1.0 - (1.0 - alpha) * 0.1) * w2 + m2

        return self.out_proj(retrieved), w1.detach(), w2.detach()


class EngramMemoryLayer(nn.Module):
    def __init__(self, embed_size, table_size=65536, num_heads=4, ngram=2, offloaded=True):
        super().__init__()
        self.embed_size = embed_size
        self.table_size = table_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        self.ngram = ngram
        self.offloaded = offloaded

        self.table = nn.Embedding(table_size, self.head_dim * num_heads)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        if offloaded:
            self.table = self.table.cpu()
            self.table.weight.requires_grad_(False)

        self.val_proj = nn.Linear(embed_size, embed_size, bias=False)
        self.gate_proj = nn.Linear(embed_size * 2, embed_size, bias=True)
        self.norm = nn.RMSNorm(embed_size)

    def hash_ngrams(self, input_ids):
        B, T = input_ids.shape
        hashes = torch.zeros((B, T, self.num_heads), dtype=torch.long, device=input_ids.device)
        primes = [1315423911, 2654435761, 2246822519, 3266489917, 668265263, 374761393]
        for h in range(self.num_heads):
            p = primes[h % len(primes)]
            acc = input_ids.long() * p
            for offset in range(1, self.ngram):
                shifted = F.pad(input_ids[:, :-offset], (offset, 0), value=0).long()
                acc = acc ^ (shifted * primes[(h + offset) % len(primes)])
            hashes[:, :, h] = torch.remainder(acc.abs(), self.table_size)
        return hashes

    def prefetch_ids(self, input_ids):
        hashes = self.hash_ngrams(input_ids)
        cpu_idx = hashes[:, :, 0].detach().cpu()
        return self.table(cpu_idx).to(input_ids.device, non_blocking=True)

    def forward(self, hidden_states, input_ids=None, prefetched=None):
        if prefetched is not None:
            raw = prefetched
        elif input_ids is not None:
            hashes = self.hash_ngrams(input_ids)
            idx = hashes[:, :, 0]
            tbl_dev = self.table.weight.device
            raw = self.table(idx.to(tbl_dev)).to(hidden_states.device, dtype=hidden_states.dtype)
        else:
            return hidden_states

        val = self.val_proj(raw.to(hidden_states.dtype))
        gate_in = torch.cat([hidden_states, val], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_in))
        return hidden_states + gate * self.norm(val)


class MixtureOfRecursionsBlock(nn.Module):
    def __init__(self, shared_block, embed_size, max_recursions=3):
        super().__init__()
        self.shared_block = shared_block
        self.embed_size = embed_size
        self.max_recursions = max_recursions
        self.depth_router = nn.Linear(embed_size, 1, bias=True)
        self.step_embed = nn.Embedding(max_recursions, embed_size)

    def forward(self, x, mask=None, past_key=None, past_value=None, position_ids=None, is_causal=True):
        B, T, C = x.shape
        out = x
        new_k, new_v = past_key, past_value
        for r in range(self.max_recursions):
            step_vec = self.step_embed(torch.tensor(r, device=x.device)).view(1, 1, C)
            halt_prob = torch.sigmoid(self.depth_router(out))
            step_out, new_k, new_v = self.shared_block(
                out + step_vec, mask=mask, past_key=new_k, past_value=new_v,
                position_ids=position_ids, is_causal=is_causal
            )
            out = halt_prob * out + (1.0 - halt_prob) * step_out
        return out, new_k, new_v


class DeepGEMMMoEAdapter(nn.Module):
    def __init__(self, embed_size, hidden_dim, num_experts=4, top_k=2):
        super().__init__()
        self.embed_size = embed_size
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.gate = nn.Linear(embed_size, num_experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(num_experts, embed_size, hidden_dim) * 0.02)
        self.w2 = nn.Parameter(torch.randn(num_experts, embed_size, hidden_dim) * 0.02)
        self.w3 = nn.Parameter(torch.randn(num_experts, hidden_dim, embed_size) * 0.02)
        self.last_gate_probs = None

    @classmethod
    def from_moe(cls, moe_module):
        experts = getattr(moe_module, "experts", getattr(moe_module, "routed_experts", None))
        n_exp = len(experts)
        sample = experts[0]
        emb = sample.w1.in_features
        hid = sample.w1.out_features
        adapter = cls(emb, hid, num_experts=n_exp, top_k=moe_module.top_k)
        adapter.gate.weight.data.copy_(moe_module.gate.weight.data)
        with torch.no_grad():
            for i, exp in enumerate(experts):
                adapter.w1[i].copy_(exp.w1.weight.data.t())
                adapter.w2[i].copy_(exp.w2.weight.data.t())
                adapter.w3[i].copy_(exp.w3.weight.data.t())
        return adapter.to(sample.w1.weight.device, dtype=sample.w1.weight.dtype)

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1, x.size(-1))
        N, C = x_flat.shape

        if _dgemm_ext is not None and x.is_cuda and hasattr(_dgemm_ext, "m_grouped_gemm_fp8_fp8_bf16_nt"):
            pass

        gate_probs = F.softmax(self.gate(x_flat), dim=-1)
        self.last_gate_probs = gate_probs
        top_w, top_idx = torch.topk(gate_probs, self.top_k, dim=-1)
        top_w = top_w / torch.clamp(top_w.sum(dim=-1, keepdim=True), min=1e-6)

        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        flat_exp = top_idx.reshape(-1)
        flat_w = top_w.reshape(-1, 1)

        order = torch.argsort(flat_exp)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        sorted_x = x_flat[sorted_tok]

        counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
        chunks = torch.split(sorted_x, counts, dim=0)

        out_chunks = []
        for e, chunk in enumerate(chunks):
            if chunk.size(0) == 0:
                out_chunks.append(chunk)
                continue
            h1 = F.silu(torch.matmul(chunk, self.w1[e]))
            h2 = torch.matmul(chunk, self.w2[e])
            out_chunks.append(torch.matmul(h1 * h2, self.w3[e]))

        merged = torch.cat(out_chunks, dim=0) * sorted_w
        out = torch.zeros_like(x_flat)
        out.index_add_(0, sorted_tok, merged.to(out.dtype))
        return out.reshape(orig_shape)


def mla_absorbed_forward(mla_module, x, mask=None, past_key=None, past_value=None, is_causal=False, position_ids=None):
    N, seq_len, _ = x.shape
    H = mla_module.heads
    d_nope = mla_module.qk_nope_head_dim
    d_rope = mla_module.qk_rope_head_dim
    d_v = mla_module.v_head_dim
    kv_rank = mla_module.kv_lora_rank

    if _fmla_ext is not None and x.is_cuda and hasattr(_fmla_ext, "flash_mla_with_kvcache"):
        pass

    q_comp = mla_module.q_norm(mla_module.wq_a(x))
    q = mla_module.wq_b(q_comp).view(N, seq_len, H, d_nope + d_rope).transpose(1, 2)
    q_nope = q[..., :d_nope]
    q_rope = q[..., d_nope:]

    kv_comp = mla_module.wkv_a(x)
    c_kv = mla_module.kv_norm(kv_comp[..., :kv_rank])
    k_rope = kv_comp[..., kv_rank:]

    past_len = 0 if past_key is None else past_key.size(1)
    total_len = past_len + seq_len
    if position_ids is not None:
        cos, sin = mla_module.rope.lookup(position_ids)
    else:
        cos, sin = mla_module.rope.get_cos_sin(total_len, x.device)
        cos = cos[past_len:total_len].unsqueeze(0)
        sin = sin[past_len:total_len].unsqueeze(0)

    q_rope = mla_module.rope.apply_rotary(q_rope, cos, sin)
    k_rope = mla_module.rope.apply_rotary(k_rope.unsqueeze(1), cos, sin).squeeze(1)

    if past_key is not None:
        c_kv = torch.cat([past_key[..., :kv_rank], c_kv], dim=1)
        k_rope = torch.cat([past_key[..., kv_rank:], k_rope], dim=1)

    new_key = torch.cat([c_kv, k_rope], dim=-1)
    new_value = c_kv

    wkv_b = mla_module.wkv_b.weight.view(H, d_nope + d_v, kv_rank)
    w_k_nope = wkv_b[:, :d_nope, :]
    w_v = wkv_b[:, d_nope:, :]

    q_absorbed = torch.einsum("bhtd,hdk->bhtk", q_nope, w_k_nope)
    k_rope_exp = k_rope.unsqueeze(1).expand(-1, H, -1, -1)
    q_full = torch.cat([q_absorbed, q_rope], dim=-1)
    k_latent_full = torch.cat([c_kv.unsqueeze(1).expand(-1, H, -1, -1), k_rope_exp], dim=-1)

    scale = 1.0 / math.sqrt(d_nope + d_rope)
    scores = torch.matmul(q_full, k_latent_full.transpose(-2, -1)) * scale
    scores = _apply_attn_mask(scores, mask=mask, is_causal=is_causal, q_len=seq_len, kv_len=c_kv.size(1), past_offset=past_len)
    probs = F.softmax(scores, dim=-1)

    o_latent = torch.matmul(probs, c_kv.unsqueeze(1).expand(-1, H, -1, -1))
    out = torch.einsum("bhtk,hdk->bhtd", o_latent, w_v)
    out = out.transpose(1, 2).contiguous().view(N, seq_len, H * d_v)
    return mla_module.fc_out(out), new_key, new_value


class TokenMergeLayer(nn.Module):
    def __init__(self, ratio=0.25):
        super().__init__()
        self.ratio = ratio

    def forward(self, x, position_ids=None):
        B, T, C = x.shape
        r = int(T * self.ratio)
        if r <= 0 or T < 4:
            return x, position_ids

        even = x[:, 0::2, :]
        odd = x[:, 1::2, :]
        n_even = even.size(1)
        n_odd = odd.size(1)
        r = min(r, n_even - 1, n_odd - 1)
        if r <= 0:
            return x, position_ids

        e_norm = F.normalize(even, dim=-1)
        o_norm = F.normalize(odd, dim=-1)
        sim = torch.bmm(e_norm, o_norm.transpose(1, 2))
        node_max, node_idx = sim.max(dim=-1)

        edge_order = torch.argsort(node_max, dim=-1, descending=True)
        unmerged_e_idx = edge_order[:, r:]
        merged_e_idx = edge_order[:, :r]

        unmerged_e = torch.gather(even, 1, unmerged_e_idx.unsqueeze(-1).expand(-1, -1, C))
        merged_e = torch.gather(even, 1, merged_e_idx.unsqueeze(-1).expand(-1, -1, C))
        dst_idx = torch.gather(node_idx, 1, merged_e_idx)

        odd_out = odd.clone()
        odd_out.scatter_add_(1, dst_idx.unsqueeze(-1).expand(-1, -1, C), merged_e)

        counts = torch.ones((B, n_odd, 1), device=x.device, dtype=x.dtype)
        counts.scatter_add_(1, dst_idx.unsqueeze(-1), torch.ones((B, r, 1), device=x.device, dtype=x.dtype))
        odd_out = odd_out / counts

        out = torch.cat([unmerged_e, odd_out], dim=1)
        if position_ids is not None:
            p_even = position_ids[:, 0::2]
            p_odd = position_ids[:, 1::2]
            p_unm = torch.gather(p_even, 1, unmerged_e_idx)
            position_ids = torch.cat([p_unm, p_odd], dim=1)
        return out, position_ids
