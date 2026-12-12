import torch
import torch.nn.functional as F

from .sampling import (
    apply_no_repeat_ngram,
    apply_repetition_penalty,
    apply_sampling,
    has_repeat_cycle,
    min_p_filtering,
    top_k_filtering,
    top_p_filtering,
)


def build_prompt(tokenizer, text, device):
    ids = tokenizer.encode(text.strip(), add_sos_eos=False)

    return torch.tensor(
        [[tokenizer.sos_id] + ids],
        dtype=torch.long,
        device=device
    )


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt_ids,
    max_new_tokens=100,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2,
    stop_ids=None,
    logits_processor=None,
    no_repeat_ngram_size=0,
    repeat_cycle_limit=0,
    past_keys=None,
    past_values=None,
    prefix_len=0,
    kv_out=None,
):
    device = prompt_ids.device

    model.eval()

    stop = {tokenizer.eos_id} | set(stop_ids or ())

    if past_keys is not None and past_values is not None and 0 < int(prefix_len) < prompt_ids.size(1):
        logits, past_keys, past_values = model(
            prompt_ids[:, int(prefix_len):],
            past_keys=past_keys,
            past_values=past_values,
            last_only=True,
        )
    else:
        logits, past_keys, past_values = model(prompt_ids, last_only=True)

    next_logits = logits[:, -1, :]

    generated = []

    for _ in range(max_new_tokens):

        step_logits = next_logits.clone()

        if tokenizer.pad_id not in stop:
            step_logits[:, tokenizer.pad_id] = -float("inf")

        step_logits = apply_repetition_penalty(
            step_logits,
            torch.tensor([generated], device=device)
            if len(generated)
            else torch.zeros((1, 0), dtype=torch.long, device=device),
            repetition_penalty
        )

        if no_repeat_ngram_size:
            step_logits = apply_no_repeat_ngram(step_logits, generated, ngram_size=no_repeat_ngram_size)

        if logits_processor is not None:
            step_logits = logits_processor(generated, step_logits)

        token = apply_sampling(step_logits, temperature, top_k, top_p, min_p)

        token_id = token.item()

        if token_id in stop:
            break

        generated.append(token_id)

        if repeat_cycle_limit:
            period = has_repeat_cycle(generated, min_period=2, max_period=24, min_repeats=repeat_cycle_limit)
            if period:
                generated = generated[:-period]
                break

        logits, past_keys, past_values = model(
            token,
            past_keys=past_keys,
            past_values=past_values
        )

        next_logits = logits[:, -1, :]

    if (
        kv_out is not None
        and past_keys is not None
        and past_values is not None
        and len(past_keys) > 0
        and past_keys[0] is not None
        and past_keys[0].dim() == 4
    ):
        all_ids = prompt_ids[0].tolist() + generated
        valid_len = min(len(all_ids), int(past_keys[0].size(2)))
        out_k, out_v = past_keys, past_values
        if valid_len < int(past_keys[0].size(2)):
            out_k, out_v = _slice_caches(past_keys, past_values, valid_len)
        kv_out["token_ids"] = all_ids[:valid_len]
        kv_out["past_keys"] = out_k
        kv_out["past_values"] = out_v

    return generated


@torch.no_grad()
def generate_mtp_speculative(
    model,
    tokenizer,
    prompt_ids,
    max_new_tokens=100,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.0,
    stop_ids=None,
    **kwargs,
):
    device = prompt_ids.device
    model.eval()
    stop = {tokenizer.eos_id} | set(stop_ids or ())

    res = model(prompt_ids, return_mtp=True)
    if len(res) == 4:
        logits, past_keys, past_values, mtp_logits = res
    else:
        logits, past_keys, past_values = res
        mtp_logits = None

    generated = []
    cur_logits = logits[:, -1, :]
    cur_mtp = mtp_logits[0][:, -1, :] if mtp_logits else None

    while len(generated) < max_new_tokens:
        tok1 = apply_sampling(cur_logits, temperature, top_k, top_p)
        tok1_id = tok1.item()
        if tok1_id in stop:
            break
        generated.append(tok1_id)
        if len(generated) >= max_new_tokens:
            break

        if cur_mtp is not None:
            tok2_pred = apply_sampling(cur_mtp, temperature, top_k, top_p)
            tok2_id = tok2_pred.item()

            res1 = model(tok1, past_keys=past_keys, past_values=past_values, return_mtp=True)
            if len(res1) == 4:
                logits1, past_keys, past_values, mtp1 = res1
            else:
                logits1, past_keys, past_values = res1
                mtp1 = None

            v_logits = logits1[:, -1, :]
            v_tok = apply_sampling(v_logits, temperature, top_k, top_p)
            v_id = v_tok.item()

            if v_id == tok2_id:
                if tok2_id in stop:
                    break
                generated.append(tok2_id)
                res2 = model(tok2_pred, past_keys=past_keys, past_values=past_values, return_mtp=True)
                if len(res2) == 4:
                    logits2, past_keys, past_values, mtp2 = res2
                else:
                    logits2, past_keys, past_values = res2
                    mtp2 = None
                cur_logits = logits2[:, -1, :]
                cur_mtp = mtp2[0][:, -1, :] if mtp2 else None
            else:
                cur_logits = v_logits
                cur_mtp = mtp1[0][:, -1, :] if mtp1 else None
        else:
            res = model(tok1, past_keys=past_keys, past_values=past_values)
            logits, past_keys, past_values = res[:3]
            cur_logits = logits[:, -1, :]
            cur_mtp = None

    return generated


def predict(model, tokenizer, text, device, **kwargs):
    prompt = build_prompt(tokenizer, text, device)

    ids = generate(model, tokenizer, prompt, **kwargs)

    return tokenizer.decode(ids)


@torch.no_grad()
def generate_stream(
    model,
    tokenizer,
    prompt_ids,
    max_new_tokens=100,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2,
    stop_ids=None,
    logits_processor=None,
    no_repeat_ngram_size=0,
    repeat_cycle_limit=0,
    past_keys=None,
    past_values=None,
    prefix_len=0,
    kv_out=None,
):
    device = prompt_ids.device

    model.eval()

    stop = {tokenizer.eos_id, tokenizer.assistant_end_id} | set(stop_ids or ())

    gen_list = []
    cur_keys = None
    cur_values = None

    try:
        if past_keys is not None and past_values is not None and 0 < int(prefix_len) < prompt_ids.size(1):
            logits, cur_keys, cur_values = model(
                prompt_ids[:, int(prefix_len):],
                past_keys=past_keys,
                past_values=past_values,
                last_only=True,
            )
        else:
            logits, cur_keys, cur_values = model(prompt_ids, last_only=True)

        next_logits = logits[:, -1, :]

        generated = torch.zeros((1, 0), dtype=torch.long, device=device)

        for _ in range(max_new_tokens):

            step_logits = next_logits.clone()

            if tokenizer.pad_id not in stop:
                step_logits[:, tokenizer.pad_id] = -float("inf")

            step_logits = apply_repetition_penalty(step_logits, generated, repetition_penalty)

            step_logits = apply_no_repeat_ngram(step_logits, gen_list, ngram_size=no_repeat_ngram_size)

            if logits_processor is not None:
                step_logits = logits_processor(gen_list, step_logits)

            token = apply_sampling(step_logits, temperature, top_k, top_p, min_p)

            token_id = token.item()

            if token_id in stop:
                break

            gen_list.append(token_id)
            if repeat_cycle_limit and has_repeat_cycle(gen_list, min_period=2, max_period=24, min_repeats=repeat_cycle_limit):
                gen_list.pop()
                break

            yield token_id

            generated = torch.cat([generated, token], dim=1)

            logits, cur_keys, cur_values = model(
                token,
                past_keys=cur_keys,
                past_values=cur_values
            )

            next_logits = logits[:, -1, :]
    finally:
        if (
            kv_out is not None
            and cur_keys is not None
            and cur_values is not None
            and len(cur_keys) > 0
            and cur_keys[0] is not None
            and cur_keys[0].dim() == 4
        ):
            all_ids = prompt_ids[0].tolist() + gen_list
            valid_len = min(len(all_ids), int(cur_keys[0].size(2)))
            out_k, out_v = cur_keys, cur_values
            if valid_len < int(cur_keys[0].size(2)):
                out_k, out_v = _slice_caches(cur_keys, cur_values, valid_len)
            kv_out["token_ids"] = all_ids[:valid_len]
            kv_out["past_keys"] = out_k
            kv_out["past_values"] = out_v


@torch.no_grad()
def generate_events(
    model,
    tokenizer,
    prompt_ids,
    max_new_tokens=100,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2,
    stop_ids=None,
    logits_processor=None,
    no_repeat_ngram_size=0,
    repeat_cycle_limit=0,
    past_keys=None,
    past_values=None,
    prefix_len=0,
    kv_out=None,
):
    control_map = {}
    for attr, name in (
        ("tool_call_start_id", "tool_call_start"),
        ("tool_call_end_id", "tool_call_end"),
        ("think_start_id", "think_start"),
        ("think_end_id", "think_end"),
        ("tool_response_start_id", "tool_response_start"),
        ("tool_response_end_id", "tool_response_end"),
    ):
        cid = getattr(tokenizer, attr, None)
        if cid is not None:
            control_map[int(cid)] = name

    for tok_id in generate_stream(
        model,
        tokenizer,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        stop_ids=stop_ids,
        logits_processor=logits_processor,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repeat_cycle_limit=repeat_cycle_limit,
        past_keys=past_keys,
        past_values=past_values,
        prefix_len=prefix_len,
        kv_out=kv_out,
    ):
        cname = control_map.get(int(tok_id))
        if cname is not None:
            yield ("control", int(tok_id), cname)
        else:
            yield ("text_id", int(tok_id), None)


def predict_stream(model, tokenizer, text, device, print_progress=False, **kwargs):
    prompt = build_prompt(tokenizer, text, device)

    output = []

    for token_id in generate_stream(model, tokenizer, prompt, **kwargs):
        output.append(token_id)

        if print_progress:
            print("\r" + tokenizer.decode(output), end="", flush=True)

    if print_progress:
        print()

    return tokenizer.decode(output)


class Beam:
    def __init__(self, seq, score, past_keys, past_values):
        self.seq = seq
        self.score = score
        self.past_keys = past_keys
        self.past_values = past_values


@torch.no_grad()
def beam_search(model, tokenizer, prompt_ids, beam_size=5, max_len=100, length_penalty=0.7):
    device = prompt_ids.device

    model.eval()

    logits, past_keys, past_values = model(prompt_ids, last_only=True)

    first_logits = logits[:, -1, :]

    beams = [Beam(torch.zeros((1, 0), dtype=torch.long, device=device), 0.0, past_keys, past_values)]

    completed = []

    for _ in range(max_len):

        candidates = []

        for beam in beams:

            if beam.seq.size(1) > 0 and beam.seq[0, -1].item() == tokenizer.eos_id:
                completed.append(beam)
                continue

            if beam.seq.size(1) == 0:
                log_probs = F.log_softmax(first_logits, dim=-1)
                k = beam.past_keys
                v = beam.past_values
            else:
                token = beam.seq[:, -1:]
                logits, k, v = model(token, past_keys=beam.past_keys, past_values=beam.past_values)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)

            values, ids = torch.topk(log_probs, beam_size)

            for i in range(beam_size):
                new_seq = torch.cat([beam.seq, ids[:, i:i + 1]], dim=1)
                candidates.append(Beam(new_seq, beam.score + values[0, i].item(), k, v))

        if len(candidates) == 0:
            break

        beams = sorted(candidates, key=lambda x: x.score, reverse=True)[:beam_size]

    completed.extend(beams)

    def score_fn(beam):
        length = beam.seq.size(1)
        return beam.score / ((5 + length) ** length_penalty)

    best = max(completed, key=score_fn)

    return best.seq[0].tolist()


def predict_beam(model, tokenizer, text, device, beam_size=5, max_len=100, length_penalty=0.7):
    prompt = build_prompt(tokenizer, text, device)

    ids = beam_search(model, tokenizer, prompt, beam_size=beam_size, max_len=max_len, length_penalty=length_penalty)

    return tokenizer.decode(ids)


def chat(
    model,
    tokenizer,
    user_message,
    device,
    max_new_tokens=150,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2
):
    prompt = "<user>" + user_message.strip() + "</user><assistant>"

    return predict(
        model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty
    )


def _slice_caches(keys, values, length):
    if keys is None:
        return None, None
    return [k[:, :, :length] for k in keys], [v[:, :, :length] for v in values]


def _step_probs(logits, temperature, top_k, top_p, min_p):
    logits = logits / max(temperature, 1e-6)

    if top_k is not None:
        logits = top_k_filtering(logits, top_k)

    if top_p is not None:
        logits = top_p_filtering(logits, top_p)

    if min_p is not None:
        logits = min_p_filtering(logits, min_p)

    return torch.softmax(logits, dim=-1)


def _prepare_step_logits(logits, tokenizer, generated_tensor, repetition_penalty):
    step = logits.clone()
    step[:, tokenizer.pad_id] = -float("inf")
    return apply_repetition_penalty(step, generated_tensor, repetition_penalty)


def _sample_step(step_logits, temperature, top_k, top_p, min_p, probs=None):
    if temperature == 0:
        return torch.argmax(step_logits, dim=-1, keepdim=True), None

    if probs is None:
        probs = _step_probs(step_logits, temperature, top_k, top_p, min_p)

    return torch.multinomial(probs, 1), probs


@torch.no_grad()
def speculative_generate(
    model,
    draft_model,
    tokenizer,
    prompt_ids,
    max_new_tokens=100,
    num_draft_tokens=4,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2,
    stop_ids=None
):
    device = prompt_ids.device

    model.eval()
    draft_model.eval()

    stop_set = {tokenizer.eos_id} | set(stop_ids or ())

    if model.window_size is not None:
        budget = model.sink_tokens + model.window_size
        if prompt_ids.size(1) + max_new_tokens + num_draft_tokens > budget:
            raise ValueError(
                "speculative decoding with a sliding window is only supported before "
                "KV eviction begins (total length within sink_tokens + window_size); "
                "use window_size=None for long-context speculative decoding"
            )

    t_logits, t_keys, t_vals = model(prompt_ids)
    d_logits, d_keys, d_vals = draft_model(prompt_ids)

    target_next = t_logits[:, -1, :]
    draft_next = d_logits[:, -1, :]

    generated = []
    stop = False
    target_forwards = 1
    draft_forwards = 1
    accepted_total = 0
    drafted_total = 0

    while not stop and len(generated) < max_new_tokens:
        gen_tensor = (
            torch.tensor([generated], dtype=torch.long, device=device)
            if generated
            else torch.zeros((1, 0), dtype=torch.long, device=device)
        )

        draft_tokens = []
        draft_probs = []

        for _ in range(num_draft_tokens):
            step_logits = _prepare_step_logits(
                draft_next, tokenizer, gen_tensor, repetition_penalty
            )
            token, probs = _sample_step(
                step_logits, temperature, top_k, top_p, min_p
            )
            draft_tokens.append(token)
            draft_probs.append(probs)
            logits, d_keys, d_vals = draft_model(
                token, past_keys=d_keys, past_values=d_vals
            )
            draft_next = logits[:, -1, :]
            draft_forwards += 1

        k = len(draft_tokens)
        drafted_total += k

        draft_input = torch.cat(draft_tokens, dim=1)
        v_logits, t_keys, t_vals = model(
            draft_input, past_keys=t_keys, past_values=t_vals
        )
        target_forwards += 1

        dists = [target_next] + [v_logits[:, i, :] for i in range(k)]

        base_len = t_keys[0].size(2) - k
        accepted = 0
        correction = None

        for j in range(k):
            d_tok = draft_tokens[j]
            step_logits = _prepare_step_logits(
                dists[j], tokenizer, gen_tensor, repetition_penalty
            )

            if temperature == 0:
                t_tok = torch.argmax(step_logits, dim=-1, keepdim=True)
                if t_tok.item() == d_tok.item():
                    accepted += 1
                else:
                    correction = t_tok
                    break
            else:
                p_t = _step_probs(step_logits, temperature, top_k, top_p, min_p)
                p_d = draft_probs[j]
                d_id = d_tok.item()
                ratio = p_t[0, d_id].item() / max(p_d[0, d_id].item(), 1e-12)
                if torch.rand(1).item() < min(1.0, ratio):
                    accepted += 1
                else:
                    residual = (p_t - p_d).clamp(min=0)
                    total = residual.sum()
                    if total > 0:
                        correction = torch.multinomial(residual / total, 1)
                    else:
                        correction = torch.argmax(step_logits, dim=-1, keepdim=True)
                    break

        accepted_total += accepted

        new_tokens = [draft_tokens[i].item() for i in range(accepted)]

        if correction is None:
            step_logits = _prepare_step_logits(
                dists[k], tokenizer, gen_tensor, repetition_penalty
            )
            next_token, _ = _sample_step(
                step_logits, temperature, top_k, top_p, min_p
            )
        else:
            next_token = correction

        for tid in new_tokens:
            if tid in stop_set or len(generated) >= max_new_tokens:
                stop = True
                break
            generated.append(tid)

        keep = base_len + accepted
        t_keys, t_vals = _slice_caches(t_keys, t_vals, keep)
        d_keys, d_vals = _slice_caches(d_keys, d_vals, keep)

        if stop or len(generated) >= max_new_tokens:
            stop = True
        else:
            tok_id = next_token.item()
            if tok_id in stop_set:
                stop = True
            else:
                generated.append(tok_id)
                logits, t_keys, t_vals = model(
                    next_token, past_keys=t_keys, past_values=t_vals
                )
                target_forwards += 1
                target_next = logits[:, -1, :]

                logits, d_keys, d_vals = draft_model(
                    next_token, past_keys=d_keys, past_values=d_vals
                )
                draft_forwards += 1
                draft_next = logits[:, -1, :]

    stats = {
        "target_forwards": target_forwards,
        "draft_forwards": draft_forwards,
        "tokens_generated": len(generated),
        "tokens_drafted": drafted_total,
        "tokens_accepted": accepted_total,
        "acceptance_rate": (accepted_total / drafted_total) if drafted_total else 0.0,
    }

    return generated, stats


def speculative_predict(
    model,
    draft_model,
    tokenizer,
    text,
    device,
    max_new_tokens=100,
    num_draft_tokens=4,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2,
    stop_ids=None
):
    prompt = build_prompt(tokenizer, text, device)

    ids, _ = speculative_generate(
        model,
        draft_model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        num_draft_tokens=num_draft_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        stop_ids=stop_ids
    )

    return tokenizer.decode(ids)


def speculative_chat(
    model,
    draft_model,
    tokenizer,
    user_message,
    device,
    max_new_tokens=150,
    num_draft_tokens=4,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    min_p=None,
    repetition_penalty=1.2
):
    prompt = "<user>" + user_message.strip() + "</user><assistant>"

    return speculative_predict(
        model,
        draft_model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=max_new_tokens,
        num_draft_tokens=num_draft_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty
    )


from .decoders import (
    CUDAGraphDecoder,
    StaticKVCache,
    generate_jacobi,
    generate_lookahead,
    generate_magicdec,
    jacobi_forcing_loss,
)
