import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def flash_decode_chunked(q, k, v, chunk_size=64):
    B, H, q_len, D = q.shape
    total_T = k.size(-2)
    scale = 1.0 / math.sqrt(D)

    if total_T <= chunk_size:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, v)

    num_chunks = math.ceil(total_T / chunk_size)
    chunk_outputs = []
    chunk_maxes = []
    chunk_sums = []

    for c in range(num_chunks):
        c_start = c * chunk_size
        c_end = min(c_start + chunk_size, total_T)
        k_chunk = k[..., c_start:c_end, :]
        v_chunk = v[..., c_start:c_end, :]

        scores = torch.matmul(q, k_chunk.transpose(-2, -1)) * scale
        m_c = scores.max(dim=-1, keepdim=True).values
        exp_scores = torch.exp(scores - m_c)
        l_c = exp_scores.sum(dim=-1, keepdim=True)
        p_c = torch.matmul(exp_scores, v_chunk)

        chunk_outputs.append(p_c)
        chunk_maxes.append(m_c)
        chunk_sums.append(l_c)

    all_maxes = torch.cat(chunk_maxes, dim=-1)
    global_max = all_maxes.max(dim=-1, keepdim=True).values

    scaled_outputs = []
    total_denom = torch.zeros_like(chunk_sums[0])

    for p_c, m_c, l_c in zip(chunk_outputs, chunk_maxes, chunk_sums):
        alpha = torch.exp(m_c - global_max)
        scaled_p = p_c * alpha
        scaled_outputs.append(scaled_p)
        total_denom = total_denom + (l_c * alpha)

    total_denom = torch.clamp(total_denom, min=1e-8)
    sum_out = torch.stack(scaled_outputs, dim=0).sum(dim=0)
    out = sum_out / total_denom
    return out


class ChunkedPrefillScheduler:
    def __init__(self, model, chunk_size=256):
        self.model = model
        self.chunk_size = chunk_size

    def prefill(self, input_ids):
        B, T = input_ids.shape
        device = input_ids.device

        if T <= self.chunk_size:
            out, kv, _ = self.model(input_ids)
            return out, kv

        num_chunks = math.ceil(T / self.chunk_size)
        accum_keys = None
        accum_values = None
        last_out = None

        for c in range(num_chunks):
            start = c * self.chunk_size
            end = min(start + self.chunk_size, T)
            chunk = input_ids[:, start:end]

            if accum_keys is None:
                last_out, accum_keys, accum_values = self.model(chunk)
            else:
                last_out, accum_keys, accum_values = self.model(chunk, past_keys=accum_keys, past_values=accum_values)

        return last_out, (accum_keys, accum_values)


def generate_chunked_prefill(
    model,
    prompt_ids,
    max_new_tokens=64,
    chunk_size=256,
    temperature=0.7,
    top_p=0.9,
):
    scheduler = ChunkedPrefillScheduler(model=model, chunk_size=chunk_size)
    last_out, past_kv = scheduler.prefill(prompt_ids)
    accum_keys, accum_values = past_kv

    curr_ids = prompt_ids.clone()
    next_logits = last_out[:, -1, :]
    if temperature > 0:
        probs = F.softmax(next_logits / temperature, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
    else:
        next_tok = next_logits.argmax(dim=-1, keepdim=True)

    curr_ids = torch.cat([curr_ids, next_tok], dim=1)

    for _ in range(max_new_tokens - 1):
        step_out, accum_keys, accum_values = model(next_tok, past_keys=accum_keys, past_values=accum_values)
        step_logits = step_out[:, -1, :]
        if temperature > 0:
            probs = F.softmax(step_logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        else:
            next_tok = step_logits.argmax(dim=-1, keepdim=True)
        curr_ids = torch.cat([curr_ids, next_tok], dim=1)

    return curr_ids
