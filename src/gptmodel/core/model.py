import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction as _liger_silu_mul_fn
except Exception:
    _liger_silu_mul_fn = None

try:
    import flashinfer
except ImportError:
    flashinfer = None

try:
    from torch.nn.attention.flex_attention import BlockMask as _FlexBlockMask
    from torch.nn.attention.flex_attention import create_block_mask as _create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention_fn
except Exception:
    _FlexBlockMask = None
    _create_block_mask = None
    _flex_attention_fn = None

_COMPILED_FLEX_ATTN = None


def _flex_attention_available(device):
    if _flex_attention_fn is None or _create_block_mask is None:
        return False
    if device.type != "cuda" or sys.platform == "win32":
        return False
    try:
        import triton

        return triton is not None
    except Exception:
        return False


def _run_flex_attention(q, k, v, block_mask, enable_gqa=False):
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return _flex_attention_fn(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None:
        _COMPILED_FLEX_ATTN = torch.compile(_flex_attention_fn)
    return _COMPILED_FLEX_ATTN(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)


def _yarn_correction_dim(num_rotations, dim, base, max_pos):
    return dim * math.log(max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))


class RotaryEmbedding:
    def __init__(self, dim, base=10000, scaling_factor=1.0, rope_scaling=None, interleaved=True):
        self.dim = dim
        self.scaling_factor = scaling_factor
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        self.mscale = 1.0
        self.base = base
        self.interleaved = interleaved

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))

        if self.rope_scaling is not None and self.rope_scaling.get("type", "").lower() == "yarn":
            factor = float(self.rope_scaling.get("factor", 1.0))
            original_max = int(self.rope_scaling.get("original_max_position_embeddings", 2048))
            beta_fast = float(self.rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(self.rope_scaling.get("beta_slow", 1.0))

            if factor != 1.0 and original_max > 1:
                low = _yarn_correction_dim(beta_slow, dim, base, original_max)
                high = _yarn_correction_dim(beta_fast, dim, base, original_max)
                if low > high:
                    low, high = high, low

                r = torch.arange(dim // 2, dtype=torch.float32)
                gamma = ((high - r) / (high - low)).clamp(0, 1) if high > low else torch.ones(dim // 2)
                inv_freq = gamma * inv_freq + (1.0 - gamma) * (inv_freq / factor)
                self.mscale = 0.1 * math.log(factor) + 1.0
        elif scaling_factor != 1.0:
            self.base = base * (scaling_factor ** (dim / (dim - 2)))
            inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2).float() / dim))

        self.inv_freq = inv_freq
        self.cache = {}
        self._prewarm_device = None
        self._prewarm_len = 0
        self._prewarm_cos = None
        self._prewarm_sin = None

    def prewarm(self, max_len, device):
        cos, sin = self.get_cos_sin(max_len, device)
        self._prewarm_device = device
        self._prewarm_len = max_len
        self._prewarm_cos = cos
        self._prewarm_sin = sin
        return cos, sin

    def get_cos_sin(self, seq_len, device):
        entry = self.cache.get(device)
        if entry is not None and entry[0].size(0) >= seq_len:
            return entry[0][:seq_len], entry[1][:seq_len]

        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq.to(device))
        if not self.interleaved:
            freqs = torch.cat((freqs, freqs), dim=-1)
        cos = torch.cos(freqs) * self.mscale
        sin = torch.sin(freqs) * self.mscale
        self.cache[device] = (cos, sin)
        return cos, sin

    def lookup(self, position_ids):
        if self._prewarm_cos is not None and self._prewarm_cos.device == position_ids.device:
            return self._prewarm_cos[position_ids], self._prewarm_sin[position_ids]
        max_pos = int(position_ids.max().item()) + 1
        cos, sin = self.get_cos_sin(max_pos, position_ids.device)
        return cos[position_ids], sin[position_ids]

    def apply_rotary(self, x, cos, sin):
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)
        if cos.dim() == 2:
            cos = cos.unsqueeze(0).unsqueeze(1)
            sin = sin.unsqueeze(0).unsqueeze(1)
        elif cos.dim() == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        if not self.interleaved:
            d = x.shape[-1]
            x1 = x[..., : d // 2]
            x2 = x[..., d // 2 :]
            rot = torch.cat((-x2, x1), dim=-1)
            return (x * cos) + (rot * sin)
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).contiguous()


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_dim):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.gate_up_proj = None
        self._use_liger = False

    def fuse_gate_up(self):
        if self.gate_up_proj is not None or self.w1 is None or self.w2 is None:
            return
        with torch.no_grad():
            w = torch.cat([self.w1.weight.data, self.w2.weight.data], dim=0).contiguous()
            proj = nn.Linear(self.d_model, 2 * self.hidden_dim, bias=False, device=w.device, dtype=w.dtype)
            proj.weight.data.copy_(w)
        self.gate_up_proj = proj
        self.w1 = None
        self.w2 = None

    def unfuse_gate_up(self):
        if self.gate_up_proj is None:
            return
        with torch.no_grad():
            w1_d, w2_d = self.gate_up_proj.weight.data.chunk(2, dim=0)
            l1 = nn.Linear(self.d_model, self.hidden_dim, bias=False, device=w1_d.device, dtype=w1_d.dtype)
            l2 = nn.Linear(self.d_model, self.hidden_dim, bias=False, device=w2_d.device, dtype=w2_d.dtype)
            l1.weight.data.copy_(w1_d.contiguous())
            l2.weight.data.copy_(w2_d.contiguous())
        self.w1 = l1
        self.w2 = l2
        self.gate_up_proj = None

    def forward(self, x):
        if self.gate_up_proj is not None:
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        else:
            gate = self.w1(x)
            up = self.w2(x)
        if self._use_liger and _liger_silu_mul_fn is not None and x.is_cuda:
            return self.w3(_liger_silu_mul_fn.apply(gate, up))
        return self.w3(F.silu(gate) * up)


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embed_size,
        heads,
        kv_heads=None,
        rope_scaling_factor=1.0,
        rope_scaling=None,
        window_size=None,
        sink_tokens=0,
        qk_clip=None,
        attn_logit_softcapping=None,
        use_flashinfer=False,
        duo_heads_mask=None,
        duo_window_size=None,
        qkv_bias=False,
        qk_norm=True,
        attn_out_bias=False,
        rope_base=10000,
        rope_interleaved=True,
        attn_backend="sdpa",
        use_dmc=False,
        quest_budget=None,
        flex_prefill=False,
        head_dim=None,
        rms_norm_eps=None,
        dropout=0.0,
    ):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.kv_heads = kv_heads if kv_heads is not None else heads
        self.window_size = window_size
        self.sink_tokens = sink_tokens
        self.head_dim = head_dim if head_dim is not None else (embed_size // heads)
        self.q_dim = self.heads * self.head_dim
        self.qk_clip = qk_clip
        self.attn_logit_softcapping = attn_logit_softcapping
        self.use_flashinfer = use_flashinfer
        self.duo_heads_mask = duo_heads_mask
        self.duo_window_size = duo_window_size
        self.qk_norm = qk_norm
        self.attn_backend = attn_backend
        self.use_dmc = use_dmc
        self.quest_budget = quest_budget
        self.flex_prefill = flex_prefill
        self.attn_dropout = float(dropout)

        if head_dim is None:
            assert self.head_dim * heads == embed_size
        assert self.heads % self.kv_heads == 0
        self.num_groups = self.heads // self.kv_heads

        self.values = nn.Linear(embed_size, self.kv_heads * self.head_dim, bias=qkv_bias)
        self.keys = nn.Linear(embed_size, self.kv_heads * self.head_dim, bias=qkv_bias)
        self.queries = nn.Linear(embed_size, self.q_dim, bias=qkv_bias)
        self.qkv_proj = None
        self.fc_out = nn.Linear(self.q_dim, embed_size, bias=attn_out_bias)
        self.rope = RotaryEmbedding(self.head_dim, base=rope_base, scaling_factor=rope_scaling_factor, rope_scaling=rope_scaling, interleaved=rope_interleaved)
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
        if use_dmc:
            from ..inference.kv_ultra import DMCAccumulator
            self.dmc = DMCAccumulator(embed_size, self.kv_heads)
        else:
            self.dmc = None
        if quest_budget is not None:
            from ..inference.kv_ultra import QuestPageSelector
            self.quest_selector = QuestPageSelector(page_size=16, token_budget=quest_budget)
        else:
            self.quest_selector = None
        if flex_prefill:
            from ..inference.kv_ultra import FlexPrefillAttention
            self.flex_attn = FlexPrefillAttention()
        else:
            self.flex_attn = None

    def fuse_qkv(self):
        if self.qkv_proj is not None or self.queries is None or self.keys is None or self.values is None:
            return
        with torch.no_grad():
            has_bias = self.queries.bias is not None
            w = torch.cat([self.queries.weight.data, self.keys.weight.data, self.values.weight.data], dim=0).contiguous()
            proj = nn.Linear(self.embed_size, w.size(0), bias=has_bias, device=w.device, dtype=w.dtype)
            proj.weight.data.copy_(w)
            if has_bias:
                b = torch.cat([self.queries.bias.data, self.keys.bias.data, self.values.bias.data], dim=0).contiguous()
                proj.bias.data.copy_(b)
        self.qkv_proj = proj
        self.queries = None
        self.keys = None
        self.values = None

    def unfuse_qkv(self):
        if self.qkv_proj is None:
            return
        kv_dim = self.kv_heads * self.head_dim
        with torch.no_grad():
            has_bias = self.qkv_proj.bias is not None
            wq, wk, wv = self.qkv_proj.weight.data.split((self.q_dim, kv_dim, kv_dim), dim=0)
            lq = nn.Linear(self.embed_size, self.q_dim, bias=has_bias, device=wq.device, dtype=wq.dtype)
            lk = nn.Linear(self.embed_size, kv_dim, bias=has_bias, device=wk.device, dtype=wk.dtype)
            lv = nn.Linear(self.embed_size, kv_dim, bias=has_bias, device=wv.device, dtype=wv.dtype)
            lq.weight.data.copy_(wq.contiguous())
            lk.weight.data.copy_(wk.contiguous())
            lv.weight.data.copy_(wv.contiguous())
            if has_bias:
                bq, bk, bv = self.qkv_proj.bias.data.split((self.q_dim, kv_dim, kv_dim), dim=0)
                lq.bias.data.copy_(bq.contiguous())
                lk.bias.data.copy_(bk.contiguous())
                lv.bias.data.copy_(bv.contiguous())
        self.queries = lq
        self.keys = lk
        self.values = lv
        self.qkv_proj = None

    def forward(self, x, mask=None, past_key=None, past_value=None, is_causal=False, position_ids=None, cache_position=None):
        N, seq_len, _ = x.shape
        if self.qkv_proj is not None:
            kv_dim = self.kv_heads * self.head_dim
            q, k, v = self.qkv_proj(x).split((self.q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(N, seq_len, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(N, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(N, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.queries(x).view(N, seq_len, self.heads, self.head_dim).transpose(1, 2)
            k = self.keys(x).view(N, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
            v = self.values(x).view(N, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.qk_clip is not None:
            q = torch.clamp(q, -self.qk_clip, self.qk_clip)
            k = torch.clamp(k, -self.qk_clip, self.qk_clip)

        if position_ids is not None:
            cos_q, sin_q = self.rope.lookup(position_ids)
            past_len = 0 if past_key is None else past_key.size(2)
        else:
            past_len = 0 if past_key is None else past_key.size(2)
            total_len = past_len + seq_len
            cos, sin = self.rope.get_cos_sin(total_len, x.device)
            cos_q = cos[past_len:total_len].unsqueeze(0)
            sin_q = sin[past_len:total_len].unsqueeze(0)

        q = self.rope.apply_rotary(q, cos_q, sin_q)
        k = self.rope.apply_rotary(k, cos_q, sin_q)

        if cache_position is not None and past_key is not None:
            past_key.index_copy_(2, cache_position, k)
            past_value.index_copy_(2, cache_position, v)
            k, v = past_key, past_value
        elif past_key is not None:
            if self.dmc is not None:
                k, v, _ = self.dmc(x, past_key, past_value, k, v)
            else:
                k = torch.cat([past_key, k], dim=2)
                v = torch.cat([past_value, v], dim=2)
            if self.window_size is not None:
                budget = self.sink_tokens + self.window_size
                if k.size(2) > budget:
                    k = torch.cat([k[:, :, :self.sink_tokens], k[:, :, -self.window_size:]], dim=2)
                    v = torch.cat([v[:, :, :self.sink_tokens], v[:, :, -self.window_size:]], dim=2)

        if self.duo_heads_mask is not None and self.duo_window_size is not None and past_key is not None and seq_len > 1 and mask is None:
            total_len = past_len + seq_len
            kv_len = k.size(2)
            col_positions = torch.arange(kv_len, device=x.device)
            row_positions = past_len + torch.arange(seq_len, device=x.device)
            allowed_retrieval = col_positions.unsqueeze(0) <= row_positions.unsqueeze(1)
            within_w = col_positions.unsqueeze(0) > (row_positions.unsqueeze(1) - self.duo_window_size)
            is_s = col_positions < self.sink_tokens
            allowed_stream = allowed_retrieval & (within_w | is_s)
            head_flags = torch.tensor(self.duo_heads_mask, device=x.device, dtype=torch.bool).view(1, -1, 1, 1)
            mask = torch.where(head_flags, allowed_retrieval.view(1, 1, seq_len, kv_len), allowed_stream.view(1, 1, seq_len, kv_len))
            mask = mask.expand(N, self.heads, seq_len, kv_len)
        elif past_key is not None and seq_len > 1 and mask is None:
            total_len = past_len + seq_len
            kv_len = k.size(2)
            if kv_len == total_len:
                col_positions = torch.arange(kv_len, device=x.device)
            else:
                col_positions = torch.cat([
                    torch.arange(self.sink_tokens, device=x.device),
                    torch.arange(total_len - (kv_len - self.sink_tokens), total_len, device=x.device),
                ])
            row_positions = past_len + torch.arange(seq_len, device=x.device)
            allowed = col_positions.unsqueeze(0) <= row_positions.unsqueeze(1)
            if self.window_size is not None:
                within_window = col_positions.unsqueeze(0) > (row_positions.unsqueeze(1) - self.window_size)
                is_sink = col_positions < self.sink_tokens
                allowed = allowed & (within_window | is_sink)
            mask = allowed.view(1, 1, seq_len, kv_len).expand(N, 1, seq_len, kv_len)

        attn_p = self.attn_dropout if self.training else 0.0
        use_gqa = self.num_groups > 1

        if _FlexBlockMask is not None and isinstance(mask, _FlexBlockMask) and self.attn_logit_softcapping is None:
            out = _run_flex_attention(q, k, v, mask, enable_gqa=use_gqa)
        elif (
            self.quest_selector is None
            and self.flex_attn is None
            and self.attn_logit_softcapping is None
            and self.attn_backend == "sdpa"
        ):
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=attn_p,
                is_causal=(is_causal and mask is None and past_key is None),
                enable_gqa=use_gqa,
            )
        else:
            k_expanded = k.repeat_interleave(self.num_groups, dim=1) if use_gqa else k
            v_expanded = v.repeat_interleave(self.num_groups, dim=1) if use_gqa else v

            if self.quest_selector is not None and past_key is not None and seq_len == 1 and mask is None:
                k_expanded, v_expanded = self.quest_selector.select_kv(q, k_expanded, v_expanded)

            if self.flex_attn is not None and past_key is None and seq_len > 32 and mask is None:
                out = self.flex_attn(q, k_expanded, v_expanded)
            elif self.attn_logit_softcapping is not None:
                scores = torch.matmul(q, k_expanded.transpose(-2, -1)) / math.sqrt(self.head_dim)
                scores = self.attn_logit_softcapping * torch.tanh(scores / self.attn_logit_softcapping)
                if mask is not None:
                    if mask.dtype == torch.bool:
                        scores = scores.masked_fill(~mask, float("-inf"))
                    else:
                        scores = scores + mask
                elif is_causal and past_key is None:
                    causal = torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool).tril()
                    scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
                probs = F.softmax(scores, dim=-1)
                if attn_p > 0.0:
                    probs = F.dropout(probs, p=attn_p)
                out = torch.matmul(probs, v_expanded)
            elif self.attn_backend != "sdpa":
                from .architectures import attn_kernel_forward
                out = attn_kernel_forward(
                    q, k_expanded, v_expanded, mask=mask,
                    dropout_p=attn_p,
                    is_causal=(is_causal and mask is None and past_key is None),
                    backend=self.attn_backend,
                )
            else:
                out = F.scaled_dot_product_attention(
                    q, k_expanded, v_expanded, attn_mask=mask,
                    dropout_p=attn_p,
                    is_causal=(is_causal and mask is None and past_key is None),
                )

        out = out.transpose(1, 2).contiguous().view(N, seq_len, self.q_dim)
        out = self.fc_out(out)
        return out, k, v


class MultiHeadLatentAttention(nn.Module):
    def __init__(
        self,
        embed_size,
        heads,
        q_lora_rank=None,
        kv_lora_rank=None,
        qk_rope_head_dim=32,
        qk_nope_head_dim=None,
        v_head_dim=None,
        rope_scaling_factor=1.0,
        rope_scaling=None,
        qk_clip=None,
        attn_logit_softcapping=None,
        absorb_weights=False,
    ):
        super().__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        self.q_lora_rank = q_lora_rank or (embed_size // 2)
        self.kv_lora_rank = kv_lora_rank or (embed_size // 2)
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim or max(16, self.head_dim - self.qk_rope_head_dim)
        self.v_head_dim = v_head_dim or self.head_dim
        self.qk_clip = qk_clip
        self.attn_logit_softcapping = attn_logit_softcapping
        self.absorb_weights = absorb_weights

        self.wq_a = nn.Linear(embed_size, self.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(self.q_lora_rank)
        self.wq_b = nn.Linear(self.q_lora_rank, self.heads * (self.qk_nope_head_dim + self.qk_rope_head_dim), bias=False)

        self.wkv_a = nn.Linear(embed_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.kv_lora_rank)
        self.wkv_b = nn.Linear(self.kv_lora_rank, self.heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False)

        self.fc_out = nn.Linear(self.heads * self.v_head_dim, embed_size, bias=False)
        self.rope = RotaryEmbedding(self.qk_rope_head_dim, scaling_factor=rope_scaling_factor, rope_scaling=rope_scaling)

    def forward(self, x, mask=None, past_key=None, past_value=None, is_causal=False, position_ids=None):
        if self.absorb_weights:
            from .architectures import mla_absorbed_forward
            return mla_absorbed_forward(
                self, x, mask=mask, past_key=past_key, past_value=past_value,
                is_causal=is_causal, position_ids=position_ids
            )
        N, seq_len, _ = x.shape

        q_comp = self.q_norm(self.wq_a(x))
        q = self.wq_b(q_comp)
        q = q.view(N, seq_len, self.heads, self.qk_nope_head_dim + self.qk_rope_head_dim).transpose(1, 2)
        q_nope = q[..., :self.qk_nope_head_dim]
        q_rope = q[..., self.qk_nope_head_dim:]

        kv_comp = self.wkv_a(x)
        c_kv = self.kv_norm(kv_comp[..., :self.kv_lora_rank])
        k_rope = kv_comp[..., self.kv_lora_rank:]

        past_len = 0 if past_key is None else past_key.size(1)
        total_len = past_len + seq_len

        if position_ids is not None:
            cos, sin = self.rope.lookup(position_ids)
        else:
            cos, sin = self.rope.get_cos_sin(total_len, x.device)
            cos = cos[past_len:total_len].unsqueeze(0)
            sin = sin[past_len:total_len].unsqueeze(0)

        q_rope = self.rope.apply_rotary(q_rope, cos, sin)
        k_rope = self.rope.apply_rotary(k_rope.unsqueeze(1), cos, sin).squeeze(1)

        if past_key is not None:
            c_kv = torch.cat([past_key[..., :self.kv_lora_rank], c_kv], dim=1)
            k_rope = torch.cat([past_key[..., self.kv_lora_rank:], k_rope], dim=1)

        new_key = torch.cat([c_kv, k_rope], dim=-1)
        new_value = c_kv

        kv_expanded = self.wkv_b(c_kv)
        kv_expanded = kv_expanded.view(N, c_kv.size(1), self.heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope = kv_expanded[..., :self.qk_nope_head_dim]
        v = kv_expanded[..., self.qk_nope_head_dim:]

        k_rope_expanded = k_rope.unsqueeze(1).expand(-1, self.heads, -1, -1)
        k_full = torch.cat([k_nope, k_rope_expanded], dim=-1)
        q_full = torch.cat([q_nope, q_rope], dim=-1)

        if self.qk_clip is not None:
            q_full = torch.clamp(q_full, -self.qk_clip, self.qk_clip)
            k_full = torch.clamp(k_full, -self.qk_clip, self.qk_clip)

        head_d = q_full.size(-1)
        if self.attn_logit_softcapping is not None:
            scores = torch.matmul(q_full, k_full.transpose(-2, -1)) / math.sqrt(head_d)
            scores = self.attn_logit_softcapping * torch.tanh(scores / self.attn_logit_softcapping)
            if mask is not None:
                if mask.dtype == torch.bool:
                    scores = scores.masked_fill(~mask, float("-inf"))
                else:
                    scores = scores + mask
            elif is_causal and past_key is None:
                causal = torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool).tril()
                scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            probs = F.softmax(scores, dim=-1)
            if self.training:
                probs = F.dropout(probs, p=0.1)
            out = torch.matmul(probs, v)
        else:
            out = F.scaled_dot_product_attention(
                q_full, k_full, v, attn_mask=mask,
                dropout_p=(0.1 if self.training else 0.0),
                is_causal=(is_causal and mask is None and past_key is None)
            )

        out = out.transpose(1, 2).contiguous().view(N, seq_len, self.heads * self.v_head_dim)
        out = self.fc_out(out)
        return out, new_key, new_value


class Mamba2Block(nn.Module):
    def __init__(self, embed_size, d_state=64, d_conv=4, expand=2):
        super().__init__()
        self.embed_size = embed_size
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * embed_size)

        self.in_proj = nn.Linear(embed_size, 2 * self.d_inner + 2 * self.d_state, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )
        self.dt_proj = nn.Linear(self.d_state, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.d_state + 1, dtype=torch.float32)).unsqueeze(0))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, embed_size, bias=False)
        self.norm = nn.RMSNorm(self.d_inner)

    def forward(self, x, mask=None, past_key=None, past_value=None, is_causal=False, position_ids=None):
        N, seq_len, _ = x.shape
        proj = self.in_proj(x)
        x_proj, gate, dt, B = torch.split(
            proj, [self.d_inner, self.d_inner, self.d_state, self.d_state], dim=-1
        )

        x_conv = x_proj.transpose(1, 2)
        if past_key is not None:
            conv_state = past_key
            x_conv_full = torch.cat([conv_state, x_conv], dim=-1)
            new_conv_state = x_conv_full[:, :, -self.d_conv + 1:]
            conv_out = F.silu(self.conv1d(x_conv_full)[:, :, -(x_conv.size(-1)):])
        else:
            new_conv_state = x_conv[:, :, -self.d_conv + 1:] if self.d_conv > 1 else x_conv[:, :, :1]
            conv_out = F.silu(self.conv1d(x_conv)[:, :, :seq_len])

        u = conv_out.transpose(1, 2)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)

        h = past_value if past_value is not None else torch.zeros((N, self.d_inner, self.d_state), device=x.device, dtype=x.dtype)
        y_list = []
        for t in range(seq_len):
            dt_t = dt[:, t, :]
            u_t = u[:, t, :]
            B_t = B[:, t, :]
            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(1))
            dB = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)
            h = h * dA + u_t.unsqueeze(-1) * dB
            y_t = torch.sum(h, dim=-1) + self.D * u_t
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)
        y = self.norm(y) * F.silu(gate)
        out = self.out_proj(y)
        return out, new_conv_state, h


class MTPBlock(nn.Module):
    def __init__(self, embed_size, heads, kv_heads=None, dropout=0.0):
        super().__init__()
        self.norm = nn.RMSNorm(embed_size)
        self.proj = nn.Linear(embed_size * 2, embed_size, bias=False)
        self.attn = MultiHeadSelfAttention(embed_size, heads, kv_heads=kv_heads)
        self.norm2 = nn.RMSNorm(embed_size)
        self.ffn = SwiGLU(embed_size, int(8 * embed_size / 3))
        self.out_norm = nn.RMSNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, tok_emb, mask=None, is_causal=True):
        combined = torch.cat([h, tok_emb], dim=-1)
        x = self.proj(combined)
        normed = self.norm(x)
        attn_out, _, _ = self.attn(normed, mask=mask, is_causal=is_causal)
        x = x + self.dropout(attn_out)
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout(ffn_out)
        return self.out_norm(x)


class GPTBlock(nn.Module):
    def __init__(
        self,
        embed_size,
        heads,
        dropout,
        kv_heads=None,
        rope_scaling_factor=1.0,
        rope_scaling=None,
        window_size=None,
        sink_tokens=0,
        use_moe=False,
        num_experts=4,
        moe_top_k=2,
        layer_type="attention",
        qk_clip=None,
        attn_logit_softcapping=None,
        use_flashinfer=False,
        use_deepseek_moe=False,
        num_shared_experts=1,
        num_routed_experts=8,
        bias_update=False,
        duo_heads_mask=None,
        duo_window_size=None,
        qkv_bias=False,
        qk_norm=True,
        intermediate_size=None,
        attn_out_bias=False,
        rope_base=10000,
        rope_interleaved=True,
        attn_backend="sdpa",
        use_dmc=False,
        quest_budget=None,
        flex_prefill=False,
        absorb_mla=False,
        use_deepgemm_moe=False,
        mor_recursions=1,
        head_dim=None,
        rms_norm_eps=None,
    ):
        super().__init__()
        self.layer_type = layer_type
        self.mor_recursions = mor_recursions
        if layer_type == "mla":
            self.self_attention = MultiHeadLatentAttention(
                embed_size,
                heads,
                rope_scaling_factor=rope_scaling_factor,
                rope_scaling=rope_scaling,
                qk_clip=qk_clip,
                attn_logit_softcapping=attn_logit_softcapping,
                absorb_weights=absorb_mla,
            )
        elif layer_type == "ssm":
            self.self_attention = Mamba2Block(embed_size)
        elif layer_type == "nsa":
            from .sparse_attention import NativeSparseAttention
            self.self_attention = NativeSparseAttention(embed_size, heads)
        elif layer_type == "infini":
            from .sparse_attention import InfiniAttention
            self.self_attention = InfiniAttention(embed_size, heads)
        elif layer_type == "deltanet":
            from .architectures import GatedDeltaNetBlock
            self.self_attention = GatedDeltaNetBlock(embed_size, heads)
        elif layer_type == "dsa":
            from .architectures import DeepSeekSparseAttention
            self.self_attention = DeepSeekSparseAttention(embed_size, heads)
        elif layer_type == "titans":
            from .architectures import TitansNeuralMemory
            self.self_attention = TitansNeuralMemory(embed_size)
        else:
            self.self_attention = MultiHeadSelfAttention(
                embed_size,
                heads,
                kv_heads,
                rope_scaling_factor=rope_scaling_factor,
                rope_scaling=rope_scaling,
                window_size=window_size,
                sink_tokens=sink_tokens,
                qk_clip=qk_clip,
                attn_logit_softcapping=attn_logit_softcapping,
                use_flashinfer=use_flashinfer,
                duo_heads_mask=duo_heads_mask,
                duo_window_size=duo_window_size,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                attn_out_bias=attn_out_bias,
                rope_base=rope_base,
                rope_interleaved=rope_interleaved,
                attn_backend=attn_backend,
                use_dmc=use_dmc,
                quest_budget=quest_budget,
                flex_prefill=flex_prefill,
                head_dim=head_dim,
                rms_norm_eps=rms_norm_eps,
                dropout=dropout,
            )

        self.norm1 = nn.RMSNorm(embed_size, eps=rms_norm_eps)
        hidden_dim = intermediate_size if intermediate_size is not None else int(8 * embed_size / 3)

        self.use_moe = use_moe or use_deepseek_moe or use_deepgemm_moe
        self.num_experts = num_experts
        self.moe_top_k = moe_top_k

        if use_deepgemm_moe:
            from .architectures import DeepGEMMMoEAdapter
            self.feed_forward = DeepGEMMMoEAdapter(
                embed_size,
                hidden_dim,
                num_experts=num_experts,
                top_k=moe_top_k,
            )
        elif use_deepseek_moe:
            from .moe import DeepSeekMoE
            self.feed_forward = DeepSeekMoE(
                embed_size,
                hidden_dim,
                num_shared_experts=num_shared_experts,
                num_routed_experts=num_routed_experts,
                top_k=moe_top_k,
                bias_update=bias_update,
            )
        elif use_moe:
            from .moe import MoEFeedForward
            self.feed_forward = MoEFeedForward(
                embed_size,
                hidden_dim,
                num_experts=num_experts,
                top_k=moe_top_k,
                bias_update=bias_update,
            )
        else:
            self.feed_forward = SwiGLU(embed_size, hidden_dim)

        self.norm2 = nn.RMSNorm(embed_size, eps=rms_norm_eps)
        self.dropout = nn.Dropout(dropout)
        if mor_recursions > 1:
            self.mor_router = nn.Linear(embed_size, 1, bias=True)
            self.mor_step_embed = nn.Embedding(mor_recursions, embed_size)
        else:
            self.mor_router = None
            self.mor_step_embed = None

    def _single_step(self, x, mask=None, past_key=None, past_value=None, position_ids=None, is_causal=True, cache_position=None):
        if self.layer_type == "nsa":
            past_kv = (past_key, past_value) if past_key is not None else None
            attn, (new_key, new_value) = self.self_attention(self.norm1(x), mask=mask, past_kv=past_kv)
        elif self.layer_type == "infini":
            past_mem = (past_key, past_value) if past_key is not None else None
            attn, (new_key, new_value) = self.self_attention(self.norm1(x), memory=past_mem)
        elif isinstance(self.self_attention, MultiHeadSelfAttention):
            attn, new_key, new_value = self.self_attention(
                self.norm1(x),
                mask,
                past_key,
                past_value,
                is_causal=is_causal,
                position_ids=position_ids,
                cache_position=cache_position,
            )
        else:
            attn, new_key, new_value = self.self_attention(
                self.norm1(x),
                mask,
                past_key,
                past_value,
                is_causal=is_causal,
                position_ids=position_ids,
            )
        x = x + self.dropout(attn)
        ff = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff)
        return x, new_key, new_value

    def forward(self, x, mask=None, past_key=None, past_value=None, position_ids=None, is_causal=True, cache_position=None):
        if self.mor_recursions <= 1 or self.mor_router is None:
            return self._single_step(x, mask=mask, past_key=past_key, past_value=past_value, position_ids=position_ids, is_causal=is_causal, cache_position=cache_position)

        out = x
        new_key, new_value = past_key, past_value
        for r in range(self.mor_recursions):
            step_vec = self.mor_step_embed(torch.tensor(r, device=x.device)).view(1, 1, x.size(-1))
            halt_prob = torch.sigmoid(self.mor_router(out))
            step_out, new_key, new_value = self._single_step(
                out + step_vec, mask=mask, past_key=past_key, past_value=past_value,
                position_ids=position_ids, is_causal=is_causal, cache_position=cache_position
            )
            out = halt_prob * out + (1.0 - halt_prob) * step_out
        return out, new_key, new_value


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id,
        embed_size=384,
        num_layers=6,
        heads=8,
        dropout=0.2,
        max_length=2048,
        kv_heads=None,
        use_checkpointing=False,
        rope_scaling_factor=1.0,
        rope_scaling=None,
        window_size=None,
        sink_tokens=0,
        use_moe=False,
        num_experts=4,
        moe_top_k=2,
        attention_type="attention",
        layer_types=None,
        qk_clip=None,
        attn_logit_softcapping=None,
        final_logit_softcapping=None,
        use_flashinfer=False,
        use_deepseek_moe=False,
        num_shared_experts=1,
        num_routed_experts=8,
        bias_update=False,
        num_mtp_depth=0,
        duo_heads_mask=None,
        duo_window_size=None,
        causal=True,
        qkv_bias=False,
        qk_norm=True,
        intermediate_size=None,
        attn_out_bias=False,
        rope_base=10000,
        rope_interleaved=True,
        scale_embeddings=True,
        attn_backend="sdpa",
        use_dmc=False,
        quest_budget=None,
        flex_prefill=False,
        absorb_mla=False,
        use_deepgemm_moe=False,
        mor_recursions=1,
        use_engram=False,
        engram_table_size=65536,
        token_merge_ratio=0.0,
        head_dim=None,
        rms_norm_eps=None,
        neftune_alpha=0.0,
    ):
        super().__init__()
        self.embed_size = embed_size
        self.max_length = max_length
        self.use_checkpointing = use_checkpointing
        self.window_size = window_size
        self.sink_tokens = sink_tokens
        self.pad_id = pad_id
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        self.final_logit_softcapping = final_logit_softcapping
        self.num_mtp_depth = num_mtp_depth
        self.causal = causal
        self.duo_heads_mask = duo_heads_mask
        self.duo_window_size = duo_window_size
        self.scale_embeddings = scale_embeddings
        self.token_merge_ratio = token_merge_ratio
        self.rms_norm_eps = rms_norm_eps
        self.use_flex_attention = False
        self.checkpoint_every_k = 1
        self.neftune_alpha = float(neftune_alpha)

        self.token_embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
        if use_engram:
            from .architectures import EngramMemoryLayer
            self.engram = EngramMemoryLayer(embed_size, table_size=engram_table_size)
        else:
            self.engram = None
        if token_merge_ratio > 0.0:
            from .architectures import TokenMergeLayer
            self.token_merger = TokenMergeLayer(ratio=token_merge_ratio)
        else:
            self.token_merger = None

        blocks = []
        for i in range(num_layers):
            if layer_types is not None and i < len(layer_types):
                l_type = layer_types[i]
            else:
                l_type = attention_type
            blocks.append(
                GPTBlock(
                    embed_size,
                    heads,
                    dropout,
                    kv_heads,
                    rope_scaling_factor=rope_scaling_factor,
                    rope_scaling=rope_scaling,
                    window_size=window_size,
                    sink_tokens=sink_tokens,
                    use_moe=use_moe,
                    num_experts=num_experts,
                    moe_top_k=moe_top_k,
                    layer_type=l_type,
                    qk_clip=qk_clip,
                    attn_logit_softcapping=attn_logit_softcapping,
                    use_flashinfer=use_flashinfer,
                    use_deepseek_moe=use_deepseek_moe,
                    num_shared_experts=num_shared_experts,
                    num_routed_experts=num_routed_experts,
                    bias_update=bias_update,
                    duo_heads_mask=duo_heads_mask,
                    duo_window_size=duo_window_size,
                    qkv_bias=qkv_bias,
                    qk_norm=qk_norm,
                    intermediate_size=intermediate_size,
                    attn_out_bias=attn_out_bias,
                    rope_base=rope_base,
                    rope_interleaved=rope_interleaved,
                    attn_backend=attn_backend,
                    use_dmc=use_dmc,
                    quest_budget=quest_budget,
                    flex_prefill=flex_prefill,
                    absorb_mla=absorb_mla,
                    use_deepgemm_moe=use_deepgemm_moe,
                    mor_recursions=mor_recursions,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        if num_mtp_depth > 0:
            self.mtp_blocks = nn.ModuleList([
                MTPBlock(embed_size, heads, kv_heads=kv_heads, dropout=dropout)
                for _ in range(num_mtp_depth)
            ])
        self.norm = nn.RMSNorm(embed_size, eps=rms_norm_eps)
        self.fc_out = nn.Linear(embed_size, vocab_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def make_causal_mask(self, x, window_size=None, sink_tokens=0, document_ids=None, is_causal=True):
        N, seq_len = x.shape
        if is_causal:
            causal = torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool).tril()
            if window_size is not None:
                within_window = torch.arange(seq_len, device=x.device).unsqueeze(0) > (
                    torch.arange(seq_len, device=x.device).unsqueeze(1) - window_size
                )
                is_sink = torch.arange(seq_len, device=x.device) < sink_tokens
                causal = causal & (within_window | is_sink.unsqueeze(0))
        else:
            causal = torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool)
        causal = causal.unsqueeze(0).unsqueeze(1).expand(N, 1, seq_len, seq_len)

        if document_ids is not None:
            same_document = (document_ids.unsqueeze(2) == document_ids.unsqueeze(1)).unsqueeze(1)
            causal = causal & same_document

        padding = (x != self.pad_id).unsqueeze(1).unsqueeze(2)
        return causal & padding

    def make_block_mask(self, x, document_ids=None, is_causal=True):
        N, seq_len = x.shape
        if document_ids is not None:
            def mask_mod(b, h, q_idx, kv_idx):
                same_doc = (document_ids[b, q_idx] == document_ids[b, kv_idx]) & (document_ids[b, kv_idx] >= 0)
                if is_causal:
                    valid = same_doc & (q_idx >= kv_idx)
                else:
                    valid = same_doc
                return valid | (q_idx == kv_idx)
        else:
            def mask_mod(b, h, q_idx, kv_idx):
                if is_causal:
                    return q_idx >= kv_idx
                return q_idx >= 0
        return _create_block_mask(mask_mod, B=N, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=x.device)

    def fuse_projections(self):
        for blk in self.blocks:
            raw = getattr(blk, "_orig_mod", blk)
            attn = getattr(raw, "self_attention", None)
            if attn is not None and hasattr(attn, "fuse_qkv"):
                attn.fuse_qkv()
            ff = getattr(raw, "feed_forward", None)
            if ff is not None and hasattr(ff, "fuse_gate_up"):
                ff.fuse_gate_up()
        return self

    def unfuse_projections(self):
        for blk in self.blocks:
            raw = getattr(blk, "_orig_mod", blk)
            attn = getattr(raw, "self_attention", None)
            if attn is not None and hasattr(attn, "unfuse_qkv"):
                attn.unfuse_qkv()
            ff = getattr(raw, "feed_forward", None)
            if ff is not None and hasattr(ff, "unfuse_gate_up"):
                ff.unfuse_gate_up()
        return self

    def moe_aux_loss(self):
        losses = [
            block.feed_forward.load_balancing_loss()
            for block in self.blocks
            if hasattr(block.feed_forward, "load_balancing_loss")
        ]
        if not losses:
            return torch.tensor(0.0)
        return torch.stack(losses).mean()

    def forward(
        self,
        input_ids,
        past_keys=None,
        past_values=None,
        position_ids=None,
        document_ids=None,
        return_mtp=False,
        is_causal=None,
        mask=None,
        cache_position=None,
        return_hidden_layers=False,
        return_hidden_states=False,
        last_only=False,
    ):
        seq_len = input_ids.size(1)
        past_len = 0 if past_keys is None else past_keys[0].size(2 if past_keys[0].dim() == 4 else 1)

        if cache_position is None and past_len + seq_len > self.max_length:
            raise ValueError("Sequence too long")

        effective_causal = self.causal if is_causal is None else is_causal

        if mask is None and past_keys is None:
            all_std_attn = all(
                isinstance(getattr(getattr(b, "_orig_mod", b), "self_attention", None), MultiHeadSelfAttention)
                and getattr(getattr(b, "_orig_mod", b).self_attention, "attn_logit_softcapping", None) is None
                and getattr(getattr(b, "_orig_mod", b).self_attention, "flex_attn", None) is None
                for b in self.blocks
            )
            can_flex = (
                self.use_flex_attention
                and document_ids is not None
                and self.window_size is None
                and self.duo_heads_mask is None
                and self.token_merger is None
                and all_std_attn
                and _flex_attention_available(input_ids.device)
            )
            if can_flex:
                mask = self.make_block_mask(input_ids, document_ids=document_ids, is_causal=effective_causal)
            else:
                can_omit_mask = (
                    self.window_size is None
                    and self.duo_heads_mask is None
                    and self.token_merger is None
                    and document_ids is None
                    and effective_causal
                    and all_std_attn
                    and not (input_ids == self.pad_id).any()
                )
                mask = (
                    self.make_causal_mask(input_ids, self.window_size, self.sink_tokens, document_ids, is_causal=effective_causal)
                    if not can_omit_mask
                    else None
                )

        tok_emb = self.token_embedding(input_ids)
        if self.scale_embeddings:
            tok_emb = tok_emb * math.sqrt(self.embed_size)
        if self.training and self.neftune_alpha > 0.0:
            mag = self.neftune_alpha / math.sqrt(float(tok_emb.size(1) * tok_emb.size(2)))
            tok_emb = tok_emb + torch.empty_like(tok_emb).uniform_(-mag, mag)
        x = self.dropout(tok_emb)
        if self.engram is not None:
            x = self.engram(x, input_ids=input_ids)

        keep_kv = not (return_hidden_states and not return_mtp and self.training)
        new_keys = []
        new_values = []
        hidden_layers = [] if return_hidden_layers else None
        merge_layer_idx = len(self.blocks) // 2

        for i, block in enumerate(self.blocks):
            past_key = None if past_keys is None else past_keys[i]
            past_value = None if past_values is None else past_values[i]

            should_ckpt = (
                self.use_checkpointing
                and self.training
                and past_keys is None
                and self.checkpoint_every_k > 0
                and (self.checkpoint_every_k == 1 or (i % self.checkpoint_every_k == 0))
            )
            if should_ckpt:
                x, k, v = grad_checkpoint(
                    block, x, mask, past_key, past_value, position_ids, effective_causal, use_reentrant=False
                )
            else:
                x, k, v = block(
                    x, mask, past_key, past_value, position_ids,
                    is_causal=effective_causal, cache_position=cache_position
                )

            if self.token_merger is not None and i == merge_layer_idx and past_keys is None:
                x, position_ids = self.token_merger(x, position_ids=position_ids)
                if mask is not None and x.size(1) != mask.size(-1):
                    mask = None

            if hidden_layers is not None:
                hidden_layers.append(x)
            if keep_kv:
                new_keys.append(k)
                new_values.append(v)

        x = self.norm(x)
        if return_hidden_states and not return_mtp:
            return None, new_keys, new_values, x

        if last_only and not return_mtp and not return_hidden_layers and x.size(1) > 1:
            x = x[:, -1:, :]

        logits = self.fc_out(x)
        if self.final_logit_softcapping is not None:
            logits = self.final_logit_softcapping * torch.tanh(logits / self.final_logit_softcapping)

        if return_hidden_layers and not return_mtp:
            return logits, new_keys, new_values, hidden_layers

        if return_mtp and hasattr(self, "mtp_blocks") and len(self.mtp_blocks) > 0:
            tok_emb = self.token_embedding(input_ids) * math.sqrt(self.embed_size)
            mtp_logits = []
            h_cur = x
            for mtp_block in self.mtp_blocks:
                h_cur = mtp_block(h_cur, tok_emb, mask=mask, is_causal=effective_causal)
                l = self.fc_out(h_cur)
                if self.final_logit_softcapping is not None:
                    l = self.final_logit_softcapping * torch.tanh(l / self.final_logit_softcapping)
                mtp_logits.append(l)
            return logits, new_keys, new_values, mtp_logits

        return logits, new_keys, new_values


def initialize_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.padding_idx is not None:
            with torch.no_grad():
                m.weight[m.padding_idx].fill_(0)


def build_model(
    vocab_size,
    pad_id,
    embed_size=256,
    num_layers=8,
    heads=8,
    dropout=0.1,
    max_length=1024,
    kv_heads=4,
    use_checkpointing=True,
    rope_scaling_factor=1.0,
    rope_scaling=None,
    window_size=None,
    sink_tokens=0,
    use_moe=False,
    num_experts=4,
    moe_top_k=2,
    attention_type="attention",
    layer_types=None,
    qk_clip=None,
    attn_logit_softcapping=None,
    final_logit_softcapping=None,
    use_flashinfer=False,
    use_deepseek_moe=False,
    num_shared_experts=1,
    num_routed_experts=8,
    bias_update=False,
    num_mtp_depth=0,
    duo_heads_mask=None,
    duo_window_size=None,
    causal=True,
    qkv_bias=False,
    qk_norm=True,
    intermediate_size=None,
    attn_out_bias=False,
    rope_base=10000,
    rope_interleaved=True,
    scale_embeddings=True,
    attn_backend="sdpa",
    use_dmc=False,
    quest_budget=None,
    flex_prefill=False,
    absorb_mla=False,
    use_deepgemm_moe=False,
    mor_recursions=1,
    use_engram=False,
    engram_table_size=65536,
    token_merge_ratio=0.0,
    head_dim=None,
    rms_norm_eps=None,
    device="cpu",
):
    if kv_heads is None or kv_heads > heads:
        kv_heads = heads
    model = GPT(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=embed_size,
        num_layers=num_layers,
        heads=heads,
        dropout=dropout,
        max_length=max_length,
        kv_heads=kv_heads,
        use_checkpointing=use_checkpointing,
        rope_scaling_factor=rope_scaling_factor,
        rope_scaling=rope_scaling,
        window_size=window_size,
        sink_tokens=sink_tokens,
        use_moe=use_moe,
        num_experts=num_experts,
        moe_top_k=moe_top_k,
        attention_type=attention_type,
        layer_types=layer_types,
        qk_clip=qk_clip,
        attn_logit_softcapping=attn_logit_softcapping,
        final_logit_softcapping=final_logit_softcapping,
        use_flashinfer=use_flashinfer,
        use_deepseek_moe=use_deepseek_moe,
        num_shared_experts=num_shared_experts,
        num_routed_experts=num_routed_experts,
        bias_update=bias_update,
        num_mtp_depth=num_mtp_depth,
        duo_heads_mask=duo_heads_mask,
        duo_window_size=duo_window_size,
        causal=causal,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        intermediate_size=intermediate_size,
        attn_out_bias=attn_out_bias,
        rope_base=rope_base,
        rope_interleaved=rope_interleaved,
        scale_embeddings=scale_embeddings,
        attn_backend=attn_backend,
        use_dmc=use_dmc,
        quest_budget=quest_budget,
        flex_prefill=flex_prefill,
        absorb_mla=absorb_mla,
        use_deepgemm_moe=use_deepgemm_moe,
        mor_recursions=mor_recursions,
        use_engram=use_engram,
        engram_table_size=engram_table_size,
        token_merge_ratio=token_merge_ratio,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
    )
    model.apply(initialize_weights)
    model.fc_out.weight = model.token_embedding.weight
    return model.to(device)
