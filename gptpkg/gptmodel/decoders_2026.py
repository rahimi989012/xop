from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def generate_jacobi(
    model,
    prompt_ids,
    max_new_tokens=64,
    block_len=4,
    max_jacobi_iters=4,
    eos_id=None,
):
    device = prompt_ids.device
    curr_ids = prompt_ids.clone()
    vocab_size = model.fc_out.out_features if hasattr(model, "fc_out") else 32000

    logits, past_keys, past_values = model(curr_ids)
    first_tok = logits[:, -1:, :].argmax(dim=-1)
    generated = [first_tok.item()]
    if eos_id is not None and generated[0] == eos_id:
        return torch.cat([curr_ids, first_tok], dim=1)

    cur_tok = first_tok
    while len(generated) < max_new_tokens:
        step_k = min(block_len, max_new_tokens - len(generated))
        guess = torch.cat([cur_tok] + [torch.randint(0, vocab_size, (1, 1), device=device) for _ in range(step_k - 1)], dim=1)

        prev_guess = guess.clone()
        new_pk, new_pv = past_keys, past_values
        for _ in range(max_jacobi_iters):
            b_logits, cand_pk, cand_pv = model(guess, past_keys=past_keys, past_values=past_values)
            preds = b_logits.argmax(dim=-1)
            next_guess = torch.cat([guess[:, :1], preds[:, :-1]], dim=1)
            if torch.equal(next_guess, prev_guess):
                guess = next_guess
                new_pk, new_pv = cand_pk, cand_pv
                break
            prev_guess = next_guess
            guess = next_guess
            new_pk, new_pv = cand_pk, cand_pv

        verify_logits, new_pk, new_pv = model(guess, past_keys=past_keys, past_values=past_values)
        verify_preds = verify_logits.argmax(dim=-1)

        accepted = []
        for i in range(step_k):
            tok_i = guess[0, i].item()
            if i == 0 or tok_i == verify_preds[0, i - 1].item():
                accepted.append(tok_i)
                if eos_id is not None and tok_i == eos_id:
                    break
            else:
                accepted.append(verify_preds[0, i - 1].item())
                break

        keep = (past_keys[0].size(2) if past_keys is not None else 0) + len(accepted)
        past_keys = [k[:, :, :keep, :] for k in new_pk]
        past_values = [v[:, :, :keep, :] for v in new_pv]

        for t in accepted[1:] if len(accepted) > 1 else []:
            generated.append(t)
            if eos_id is not None and t == eos_id:
                break

        if eos_id is not None and generated and generated[-1] == eos_id:
            break
        cur_tok = verify_preds[:, min(len(accepted) - 1, step_k - 1) : min(len(accepted), step_k)]
        if len(generated) < max_new_tokens:
            generated.append(cur_tok.item())
            if eos_id is not None and cur_tok.item() == eos_id:
                break

    out_tensor = torch.tensor([generated[:max_new_tokens]], dtype=torch.long, device=device)
    return torch.cat([prompt_ids, out_tensor], dim=1)


def jacobi_forcing_loss(model, input_ids, targets, block_len=4, ignore_index=-100):
    B, T = input_ids.shape
    noisy = input_ids.clone()
    vocab_size = model.fc_out.out_features if hasattr(model, "fc_out") else 32000
    if T > block_len:
        rand_tail = torch.randint(0, vocab_size, (B, block_len), device=input_ids.device)
        noisy[:, -block_len:] = rand_tail
    logits, _, _ = model(noisy)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index)


@torch.no_grad()
def generate_lookahead(
    model,
    prompt_ids,
    max_new_tokens=64,
    window_size=4,
    ngram_size=3,
    eos_id=None,
):
    device = prompt_ids.device
    ngram_pool = defaultdict(list)

    logits, past_keys, past_values = model(prompt_ids)
    cur_tok = logits[:, -1:, :].argmax(dim=-1)
    generated = [cur_tok.item()]
    if eos_id is not None and generated[0] == eos_id:
        return torch.cat([prompt_ids, cur_tok], dim=1)

    seq = prompt_ids[0].tolist() + generated
    for idx in range(max(0, len(seq) - ngram_size)):
        key = seq[idx]
        gram = tuple(seq[idx + 1 : idx + ngram_size])
        if gram not in ngram_pool[key]:
            ngram_pool[key].append(gram)

    while len(generated) < max_new_tokens:
        last_tok = generated[-1]
        cands = ngram_pool.get(last_tok, [])[:2]
        if not cands:
            logits, past_keys, past_values = model(cur_tok, past_keys=past_keys, past_values=past_values)
            nxt = logits[:, -1:, :].argmax(dim=-1)
            tok_val = nxt.item()
            generated.append(tok_val)
            ngram_pool[last_tok].append((tok_val,))
            cur_tok = nxt
            if eos_id is not None and tok_val == eos_id:
                break
            continue

        best_gram = cands[0]
        draft_seq = torch.tensor([[last_tok] + list(best_gram)], dtype=torch.long, device=device)
        base_len = past_keys[0].size(2) if past_keys is not None else 0
        v_logits, new_pk, new_pv = model(draft_seq, past_keys=past_keys, past_values=past_values)
        v_preds = v_logits.argmax(dim=-1)[0]

        accepted = []
        for i, expected in enumerate(best_gram):
            pred = v_preds[i].item()
            if pred == expected:
                accepted.append(pred)
                if eos_id is not None and pred == eos_id:
                    break
            else:
                accepted.append(pred)
                break

        keep = base_len + 1 + len(accepted)
        past_keys = [k[:, :, :keep, :] for k in new_pk]
        past_values = [v[:, :, :keep, :] for v in new_pv]

        for t in accepted:
            generated.append(t)
            if len(generated) >= max_new_tokens or (eos_id is not None and t == eos_id):
                break
        if eos_id is not None and generated[-1] == eos_id:
            break
        cur_tok = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)

    return torch.cat([prompt_ids, torch.tensor([generated[:max_new_tokens]], dtype=torch.long, device=device)], dim=1)


@torch.no_grad()
def generate_magicdec(
    model,
    prompt_ids,
    max_new_tokens=64,
    draft_steps=4,
    sink_tokens=4,
    draft_window=32,
    eos_id=None,
):
    device = prompt_ids.device
    logits, past_keys, past_values = model(prompt_ids)
    cur_tok = logits[:, -1:, :].argmax(dim=-1)
    generated = [cur_tok.item()]
    if eos_id is not None and generated[0] == eos_id:
        return torch.cat([prompt_ids, cur_tok], dim=1)

    while len(generated) < max_new_tokens:
        kv_len = past_keys[0].size(2)
        if kv_len > sink_tokens + draft_window:
            d_keys = [torch.cat([k[:, :, :sink_tokens, :], k[:, :, -draft_window:, :]], dim=2) for k in past_keys]
            d_vals = [torch.cat([v[:, :, :sink_tokens, :], v[:, :, -draft_window:, :]], dim=2) for v in past_values]
        else:
            d_keys = past_keys
            d_vals = past_values

        draft_toks = [cur_tok]
        step_tok = cur_tok
        for _ in range(draft_steps):
            d_logits, d_keys, d_vals = model(step_tok, past_keys=d_keys, past_values=d_vals)
            step_tok = d_logits[:, -1:, :].argmax(dim=-1)
            draft_toks.append(step_tok)

        verify_in = torch.cat(draft_toks, dim=1)
        v_logits, new_pk, new_pv = model(verify_in, past_keys=past_keys, past_values=past_values)
        v_preds = v_logits.argmax(dim=-1)[0]

        accepted = []
        for i in range(len(draft_toks) - 1):
            pred = v_preds[i].item()
            expected = draft_toks[i + 1].item()
            if pred == expected:
                accepted.append(pred)
                if eos_id is not None and pred == eos_id:
                    break
            else:
                accepted.append(pred)
                break

        keep = kv_len + 1 + len(accepted)
        past_keys = [k[:, :, :keep, :] for k in new_pk]
        past_values = [v[:, :, :keep, :] for v in new_pv]

        for t in accepted:
            generated.append(t)
            if len(generated) >= max_new_tokens or (eos_id is not None and t == eos_id):
                break
        if eos_id is not None and generated[-1] == eos_id:
            break
        cur_tok = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)

    return torch.cat([prompt_ids, torch.tensor([generated[:max_new_tokens]], dtype=torch.long, device=device)], dim=1)


class StaticKVCache:
    def __init__(self, num_layers, batch_size, kv_heads, max_len, head_dim, device="cpu", dtype=torch.float32):
        self.num_layers = num_layers
        self.max_len = max_len
        self.keys = [
            torch.zeros((batch_size, kv_heads, max_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.values = [
            torch.zeros((batch_size, kv_heads, max_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.cur_len = 0

    def update(self, layer_idx, k, v, start_pos):
        end_pos = start_pos + k.size(2)
        self.keys[layer_idx][:, :, start_pos:end_pos, :].copy_(k)
        self.values[layer_idx][:, :, start_pos:end_pos, :].copy_(v)
        return self.keys[layer_idx][:, :, :end_pos, :], self.values[layer_idx][:, :, :end_pos, :]


class CUDAGraphDecoder:
    def __init__(self, model, batch_size=1, max_len=512, compile_model=False):
        self.model = model
        self.batch_size = batch_size
        self.max_len = max_len
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.graph = None
        self.static_input = None
        self.static_pos = None
        self.static_mask = None
        self.static_logits = None

        attn0 = model.blocks[0].self_attention
        kv_heads = getattr(attn0, "kv_heads", getattr(attn0, "heads", 8))
        head_dim = getattr(attn0, "head_dim", model.embed_size // 8)
        self.static_cache = StaticKVCache(
            len(model.blocks), batch_size, kv_heads, max_len, head_dim,
            device=self.device, dtype=self.dtype
        )

        if compile_model and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(model, mode="reduce-overhead")
            except Exception:
                pass

    def _fixed_step_forward(self, tok_tensor, pos_tensor, mask_tensor):
        pos_ids = pos_tensor.view(1, 1).expand(tok_tensor.size(0), 1)
        logits, _, _ = self.model(
            tok_tensor,
            past_keys=self.static_cache.keys,
            past_values=self.static_cache.values,
            position_ids=pos_ids,
            mask=mask_tensor,
            cache_position=pos_tensor,
        )
        return logits

    def capture(self):
        if self.device.type != "cuda":
            return False
        for blk in self.model.blocks:
            rope = getattr(getattr(blk, "self_attention", None), "rope", None)
            if rope is not None and hasattr(rope, "prewarm"):
                rope.prewarm(self.max_len, self.device)
        self.static_input = torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
        self.static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_mask = torch.zeros((1, 1, 1, self.max_len), dtype=torch.bool, device=self.device)
        self.static_mask[:, :, :, 0] = True
        try:
            with torch.no_grad():
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._fixed_step_forward(self.static_input, self.static_pos, self.static_mask)
                torch.cuda.current_stream().wait_stream(s)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.static_logits = self._fixed_step_forward(self.static_input, self.static_pos, self.static_mask)
                self.graph = g
            return True
        except Exception:
            self.graph = None
            return False

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=32, eos_id=None):
        self.model.eval()
        T = prompt_ids.size(1)
        for k_buf, v_buf in zip(self.static_cache.keys, self.static_cache.values):
            k_buf.zero_()
            v_buf.zero_()

        logits, pre_k, pre_v = self.model(prompt_ids)
        for i in range(len(pre_k)):
            self.static_cache.keys[i][:, :, :T, :].copy_(pre_k[i])
            self.static_cache.values[i][:, :, :T, :].copy_(pre_v[i])

        if self.static_mask is None:
            self.static_mask = torch.zeros((1, 1, 1, self.max_len), dtype=torch.bool, device=self.device)
        else:
            self.static_mask.zero_()
        self.static_mask[:, :, :, :T] = True

        if self.static_input is None:
            self.static_input = torch.zeros((self.batch_size, 1), dtype=torch.long, device=self.device)
        if self.static_pos is None:
            self.static_pos = torch.zeros((1,), dtype=torch.long, device=self.device)

        cur_pos = T
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        generated = [next_tok.item()]

        for _ in range(max_new_tokens - 1):
            if (eos_id is not None and next_tok.item() == eos_id) or cur_pos >= self.max_len - 1:
                break
            self.static_input.copy_(next_tok)
            self.static_pos.fill_(cur_pos)
            self.static_mask[:, :, :, cur_pos] = True
            if self.graph is not None:
                self.graph.replay()
                step_logits = self.static_logits
            else:
                step_logits = self._fixed_step_forward(self.static_input, self.static_pos, self.static_mask)
            cur_pos += 1
            next_tok = step_logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok.item())

        return torch.cat([prompt_ids, torch.tensor([generated], dtype=torch.long, device=self.device)], dim=1)
