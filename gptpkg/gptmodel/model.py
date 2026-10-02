import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def _yarn_correction_dim(num_rotations, dim, base, max_pos):
    return dim * math.log(max_pos / (num_rotations * 2 * math.pi)) / (2 * math.log(base))


class RotaryEmbedding:

    def __init__(
        self,
        dim,
        base=10000,
        scaling_factor=1.0,
        rope_scaling=None
    ):
        self.dim = dim
        self.scaling_factor = scaling_factor
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        self.mscale = 1.0
        self.base = base

        inv_freq = 1.0 / (
            base ** (
                torch.arange(
                    0,
                    dim,
                    2
                ).float() / dim
            )
        )

        if (
            self.rope_scaling is not None
            and self.rope_scaling.get("type", "").lower() == "yarn"
        ):
            factor = float(self.rope_scaling.get("factor", 1.0))
            original_max = int(
                self.rope_scaling.get("original_max_position_embeddings", 2048)
            )
            beta_fast = float(self.rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(self.rope_scaling.get("beta_slow", 1.0))

            if factor != 1.0 and original_max > 1:
                low = _yarn_correction_dim(
                    beta_slow, dim, base, original_max
                )
                high = _yarn_correction_dim(
                    beta_fast, dim, base, original_max
                )

                if low > high:
                    low, high = high, low

                r = torch.arange(
                    dim // 2,
                    dtype=torch.float32
                )

                gamma = (
                    ((high - r) / (high - low)).clamp(0, 1)
                    if high > low
                    else torch.ones(dim // 2)
                )

                inv_freq = (
                    gamma * inv_freq
                    + (1.0 - gamma) * (inv_freq / factor)
                )

                self.mscale = 0.1 * math.log(factor) + 1.0

        elif scaling_factor != 1.0:
            self.base = base * (
                scaling_factor ** (dim / (dim - 2))
            )

            inv_freq = 1.0 / (
                self.base ** (
                    torch.arange(
                        0,
                        dim,
                        2
                    ).float() / dim
                )
            )

        self.inv_freq = inv_freq

        self.cache = {}


    def get_cos_sin(
        self,
        seq_len,
        device
    ):

        key = (
            seq_len,
            device
        )

        if key in self.cache:
            return self.cache[key]


        t = torch.arange(
            seq_len,
            device=device
        ).float()


        freqs = torch.outer(
            t,
            self.inv_freq.to(device)
        )


        cos = torch.cos(freqs) * self.mscale
        sin = torch.sin(freqs) * self.mscale


        self.cache[key] = (
            cos,
            sin
        )

        return cos, sin


    def lookup(
        self,
        position_ids
    ):

        max_pos = int(
            position_ids.max().item()
        ) + 1

        cos, sin = self.get_cos_sin(
            max_pos,
            position_ids.device
        )

        cos_gathered = cos[position_ids]
        sin_gathered = sin[position_ids]

        return cos_gathered, sin_gathered



    def apply_rotary(
        self,
        x,
        cos,
        sin
    ):

        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)


        x1 = x[..., ::2]
        x2 = x[..., 1::2]


        return torch.stack(
            (
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos
            ),
            dim=-1
        ).flatten(-2).contiguous()



class SwiGLU(nn.Module):

    def __init__(
        self,
        d_model,
        hidden_dim
    ):
        super().__init__()

        self.w1 = nn.Linear(
            d_model,
            hidden_dim,
            bias=False
        )

        self.w2 = nn.Linear(
            d_model,
            hidden_dim,
            bias=False
        )

        self.w3 = nn.Linear(
            hidden_dim,
            d_model,
            bias=False
        )


    def forward(self, x):

        gate = F.silu(
            self.w1(x)
        )

        value = self.w2(x)

        return self.w3(
            gate * value
        )


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        embed_size,
        heads,
        kv_heads=None,
        rope_scaling_factor=1.0,
        rope_scaling=None,
        window_size=None,
        sink_tokens=0
    ):

        super().__init__()

        self.embed_size = embed_size
        self.heads = heads
        self.kv_heads = kv_heads if kv_heads is not None else heads
        self.window_size = window_size
        self.sink_tokens = sink_tokens

        self.head_dim = embed_size // heads


        assert (
            self.head_dim * heads == embed_size
        )

        assert (
            self.heads % self.kv_heads == 0
        )

        self.num_groups = self.heads // self.kv_heads


        self.values = nn.Linear(
            embed_size,
            self.kv_heads * self.head_dim,
            bias=False
        )

        self.keys = nn.Linear(
            embed_size,
            self.kv_heads * self.head_dim,
            bias=False
        )

        self.queries = nn.Linear(
            embed_size,
            embed_size,
            bias=False
        )


        self.fc_out = nn.Linear(
            embed_size,
            embed_size
        )


        self.rope = RotaryEmbedding(
            self.head_dim,
            scaling_factor=rope_scaling_factor,
            rope_scaling=rope_scaling
        )


        self.q_norm = nn.RMSNorm(
            self.head_dim
        )

        self.k_norm = nn.RMSNorm(
            self.head_dim
        )



    def forward(
        self,
        x,
        mask=None,
        past_key=None,
        past_value=None,
        is_causal=False,
        position_ids=None
    ):


        N, seq_len, _ = x.shape


        q = self.queries(x)
        k = self.keys(x)
        v = self.values(x)



        q = q.view(
            N,
            seq_len,
            self.heads,
            self.head_dim
        ).transpose(
            1,
            2
        )


        k = k.view(
            N,
            seq_len,
            self.kv_heads,
            self.head_dim
        ).transpose(
            1,
            2
        )


        v = v.view(
            N,
            seq_len,
            self.kv_heads,
            self.head_dim
        ).transpose(
            1,
            2
        )

        q = self.q_norm(q)
        k = self.k_norm(k)

        if position_ids is not None:

            cos_q, sin_q = self.rope.lookup(
                position_ids
            )

        else:

            past_len = (
                0
                if past_key is None
                else past_key.size(2)
            )


            total_len = past_len + seq_len



            cos, sin = self.rope.get_cos_sin(
                total_len,
                x.device
            )


            cos_q = cos[
                past_len:
                past_len + seq_len
            ].unsqueeze(0)

            sin_q = sin[
                past_len:
                past_len + seq_len
            ].unsqueeze(0)



        q = self.rope.apply_rotary(
            q,
            cos_q,
            sin_q
        )


        k = self.rope.apply_rotary(
            k,
            cos_q,
            sin_q
        )



        if past_key is not None:

            k = torch.cat(
                [
                    past_key,
                    k
                ],
                dim=2
            )


            v = torch.cat(
                [
                    past_value,
                    v
                ],
                dim=2
            )


            if self.window_size is not None:

                budget = self.sink_tokens + self.window_size

                if k.size(2) > budget:

                    k = torch.cat(
                        [
                            k[:, :, :self.sink_tokens],
                            k[:, :, -self.window_size:]
                        ],
                        dim=2
                    )

                    v = torch.cat(
                        [
                            v[:, :, :self.sink_tokens],
                            v[:, :, -self.window_size:]
                        ],
                        dim=2
                    )



        if past_key is not None and seq_len > 1 and mask is None:

            total_len = past_len + seq_len

            kv_len = k.size(2)

            if kv_len == total_len:
                col_positions = torch.arange(
                    kv_len,
                    device=x.device
                )
            else:
                col_positions = torch.cat(
                    [
                        torch.arange(
                            self.sink_tokens,
                            device=x.device
                        ),
                        torch.arange(
                            total_len - (kv_len - self.sink_tokens),
                            total_len,
                            device=x.device
                        )
                    ]
                )

            row_positions = past_len + torch.arange(
                seq_len,
                device=x.device
            )

            allowed = col_positions.unsqueeze(0) <= row_positions.unsqueeze(1)

            if self.window_size is not None:
                within_window = col_positions.unsqueeze(0) > (
                    row_positions.unsqueeze(1) - self.window_size
                )
                is_sink = col_positions < self.sink_tokens
                allowed = allowed & (within_window | is_sink)

            mask = allowed.view(
                1,
                1,
                seq_len,
                kv_len
            ).expand(
                N,
                1,
                seq_len,
                kv_len
            )


        k_expanded = k.repeat_interleave(
            self.num_groups,
            dim=1
        )

        v_expanded = v.repeat_interleave(
            self.num_groups,
            dim=1
        )



        out = F.scaled_dot_product_attention(
            q,
            k_expanded,
            v_expanded,
            attn_mask=mask,
            dropout_p=(
                0.1
                if self.training
                else 0.0
            ),
            is_causal=(
                is_causal
                and mask is None
                and past_key is None
            )
        )



        out = out.transpose(
            1,
            2
        ).contiguous().view(
            N,
            seq_len,
            self.embed_size
        )


        out = self.fc_out(out)


        return out, k, v


# =====================================================================
# GPT Block
# =====================================================================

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
        moe_top_k=2
    ):

        super().__init__()

        self.self_attention = MultiHeadSelfAttention(
            embed_size,
            heads,
            kv_heads,
            rope_scaling_factor=rope_scaling_factor,
            rope_scaling=rope_scaling,
            window_size=window_size,
            sink_tokens=sink_tokens
        )

        self.norm1 = nn.RMSNorm(
            embed_size
        )


        hidden_dim = int(
            8 * embed_size / 3
        )


        self.use_moe = use_moe
        self.num_experts = num_experts
        self.moe_top_k = moe_top_k

        if use_moe:
            from .moe import MoEFeedForward

            self.feed_forward = MoEFeedForward(
                embed_size,
                hidden_dim,
                num_experts=num_experts,
                top_k=moe_top_k
            )
        else:
            self.feed_forward = SwiGLU(
                embed_size,
                hidden_dim
            )


        self.norm2 = nn.RMSNorm(
            embed_size
        )


        self.dropout = nn.Dropout(
            dropout
        )



    def forward(
        self,
        x,
        mask=None,
        past_key=None,
        past_value=None,
        position_ids=None
    ):


        attn, new_key, new_value = self.self_attention(
            self.norm1(x),
            mask,
            past_key,
            past_value,
            is_causal=True,
            position_ids=position_ids
        )


        x = x + self.dropout(
            attn
        )


        ff = self.feed_forward(
            self.norm2(x)
        )


        x = x + self.dropout(
            ff
        )


        return (
            x,
            new_key,
            new_value
        )



# =====================================================================
# GPT Model
# =====================================================================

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
        moe_top_k=2
    ):

        super().__init__()


        self.embed_size = embed_size
        self.max_length = max_length
        self.use_checkpointing = use_checkpointing
        self.window_size = window_size
        self.sink_tokens = sink_tokens
        self.pad_id = pad_id
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None


        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_size,
            padding_idx=pad_id
        )



        self.blocks = nn.ModuleList(
            [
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
                    moe_top_k=moe_top_k
                )
                for _ in range(num_layers)
            ]
        )



        self.norm = nn.RMSNorm(
            embed_size
        )


        self.fc_out = nn.Linear(
            embed_size,
            vocab_size,
            bias=False
        )


        self.dropout = nn.Dropout(
            dropout
        )



    def make_causal_mask(
        self,
        x,
        window_size=None,
        sink_tokens=0,
        document_ids=None
    ):

        N, seq_len = x.shape


        causal = torch.tril(
            torch.ones(
                (
                    seq_len,
                    seq_len
                ),
                device=x.device
            )
        ).bool()


        if window_size is not None:

            idx = torch.arange(
                seq_len,
                device=x.device
            )

            distance = idx.unsqueeze(1) - idx.unsqueeze(0)

            within_window = (
                (distance >= 0)
                & (distance < window_size)
            )

            is_sink = idx.unsqueeze(0) < sink_tokens

            causal = causal & (
                within_window | is_sink
            )


        causal = causal.unsqueeze(
            0
        ).unsqueeze(
            1
        ).expand(
            N,
            1,
            seq_len,
            seq_len
        )


        if document_ids is not None:

            same_document = (
                document_ids.unsqueeze(2)
                == document_ids.unsqueeze(1)
            ).unsqueeze(1)

            causal = causal & same_document


        padding = (
            x != self.pad_id
        ).unsqueeze(
            1
        ).unsqueeze(
            2
        )


        return causal & padding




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
        document_ids=None
    ):


        seq_len = input_ids.size(1)


        past_len = (
            0
            if past_keys is None
            else past_keys[0].size(2)
        )


        if past_len + seq_len > self.max_length:
            raise ValueError(
                "Sequence too long"
            )



        mask = (
            self.make_causal_mask(
                input_ids,
                self.window_size,
                self.sink_tokens,
                document_ids
            )
            if past_keys is None
            else None
        )



        x = self.dropout(
            self.token_embedding(input_ids)
            * math.sqrt(self.embed_size)
        )



        new_keys = []
        new_values = []



        for i, block in enumerate(
            self.blocks
        ):


            past_key = (
                None
                if past_keys is None
                else past_keys[i]
            )


            past_value = (
                None
                if past_values is None
                else past_values[i]
            )



            if (
                self.use_checkpointing
                and self.training
                and past_keys is None
            ):

                x, k, v = grad_checkpoint(
                    block,
                    x,
                    mask,
                    past_key,
                    past_value,
                    position_ids,
                    use_reentrant=False
                )

            else:

                x, k, v = block(
                    x,
                    mask,
                    past_key,
                    past_value,
                    position_ids
                )


            new_keys.append(k)
            new_values.append(v)



        x = self.norm(x)


        logits = self.fc_out(
            x
        )


        return (
            logits,
            new_keys,
            new_values
        )



def initialize_weights(
    m
):

    if isinstance(
        m,
        nn.Linear
    ):

        nn.init.normal_(
            m.weight,
            mean=0.0,
            std=0.02
        )


        if m.bias is not None:

            nn.init.zeros_(
                m.bias
            )



    elif isinstance(
        m,
        nn.Embedding
    ):


        nn.init.normal_(
            m.weight,
            mean=0.0,
            std=0.02
        )


        if m.padding_idx is not None:

            with torch.no_grad():

                m.weight[
                    m.padding_idx
                ].fill_(0)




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
    device="cpu"
):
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
        moe_top_k=moe_top_k
    )

    model.apply(initialize_weights)

    model.fc_out.weight = model.token_embedding.weight

    return model.to(device)
