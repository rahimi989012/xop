from collections import OrderedDict
import json
from pathlib import Path
import threading

from ..core.checkpoint import load_gpt_model, load_gpt_model_safetensors
from ..core.model import MultiHeadSelfAttention
from ..core.utils import get_device
from ..inference.generation import build_prompt, generate, generate_events
from ..inference.grammar import AtomicToolSchemaProcessor
from ..tokenization.tokenizer import QwenTokenizer, Tokenizer


def _longest_common_prefix(a, b):
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class PrefixKVCache:
    def __init__(self, max_entries=2, min_prefix_tokens=16):
        self.max_entries = max(0, int(max_entries))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self._entries = OrderedDict()
        self._next_id = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def clear(self):
        with self._lock:
            self._entries.clear()

    def match(self, token_ids, device=None):
        if self.max_entries <= 0:
            return 0, None, None
        toks = tuple(int(t) for t in token_ids)
        max_allowed = len(toks) - 1
        if max_allowed < self.min_prefix_tokens:
            with self._lock:
                self.misses += 1
            return 0, None, None
        with self._lock:
            best_key = None
            best_lcp = 0
            best_entry = None
            for key, entry in self._entries.items():
                cached_toks, ck, cv = entry
                if device is not None and ck and ck[0].device != device:
                    continue
                lcp = min(_longest_common_prefix(cached_toks, toks), max_allowed)
                if lcp > best_lcp:
                    best_lcp = lcp
                    best_key = key
                    best_entry = entry
            if best_lcp >= self.min_prefix_tokens and best_entry is not None:
                self._entries.move_to_end(best_key)
                self.hits += 1
                _, ck, cv = best_entry
                pk = [k[:, :, :best_lcp, :] for k in ck]
                pv = [v[:, :, :best_lcp, :] for v in cv]
                return best_lcp, pk, pv
            self.misses += 1
            return 0, None, None

    def put(self, token_ids, past_keys, past_values):
        if self.max_entries <= 0 or past_keys is None or past_values is None:
            return
        if len(past_keys) == 0 or past_keys[0] is None or past_keys[0].dim() != 4:
            return
        toks = tuple(int(t) for t in token_ids)
        kv_len = int(past_keys[0].size(2))
        valid_len = min(len(toks), kv_len)
        if valid_len < self.min_prefix_tokens:
            return
        toks = toks[:valid_len]
        ck = [k[:, :, :valid_len, :].detach() for k in past_keys]
        cv = [v[:, :, :valid_len, :].detach() for v in past_values]
        with self._lock:
            replace_key = None
            for key, (cached_toks, _, _) in self._entries.items():
                if cached_toks == toks or (len(cached_toks) <= len(toks) and toks[:len(cached_toks)] == cached_toks):
                    replace_key = key
                    break
            if replace_key is not None:
                self._entries[replace_key] = (toks, ck, cv)
                self._entries.move_to_end(replace_key)
            else:
                self._next_id += 1
                self._entries[self._next_id] = (toks, ck, cv)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)


class BaseModelBackend:
    def chat_with_options(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None, tool_specs=None):
        raise NotImplementedError

    def stream_chat(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None, tool_specs=None):
        text = self.chat_with_options(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            tool_specs=tool_specs,
        )
        if text:
            yield text

    def count_tokens(self, text_or_messages):
        if isinstance(text_or_messages, str):
            return max(1, (len(text_or_messages) + 3) // 4)
        total = 0
        for m in text_or_messages:
            c = m.get("content") or ""
            if isinstance(c, list):
                c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
            total += max(1, (len(str(c)) + 3) // 4)
        return total


class ModelEngine(BaseModelBackend):
    def __init__(
        self,
        checkpoint_path=None,
        tokenizer_path=None,
        device=None,
        max_new_tokens=512,
        context_length=4096,
        temperature=0.2,
        top_k=50,
        top_p=0.9,
        min_p=None,
        repetition_penalty=1.15,
        logits_processor=None,
        model=None,
        tokenizer=None,
        enable_prefix_cache=True,
        prefix_cache_max_entries=2,
        prefix_cache_min_tokens=16,
    ):
        self.device = device or get_device()
        if model is not None:
            self.model = model.to(self.device)
            self.tokenizer = tokenizer
        else:
            if tokenizer_path is None:
                ckpt_dir = Path(checkpoint_path).parent
                cand_qwen = ckpt_dir / "qwen2.5_coder_1.5b"
                cand_sp = ckpt_dir / "sp.model"
                if (ckpt_dir / "tokenizer.json").exists():
                    tokenizer_path = ckpt_dir
                elif cand_qwen.is_dir():
                    tokenizer_path = cand_qwen
                else:
                    tokenizer_path = cand_sp
            tok_p = Path(tokenizer_path)
            if tok_p.is_dir() or tok_p.name in ("tokenizer.json", "vocab.json"):
                self.tokenizer = QwenTokenizer.load(str(tok_p))
            else:
                self.tokenizer = Tokenizer.load(str(tok_p))

            if str(checkpoint_path).endswith(".safetensors"):
                self.model = load_gpt_model_safetensors(str(checkpoint_path), self.device)
            else:
                self.model = load_gpt_model(str(checkpoint_path), self.device)

        trained_ctx = getattr(self.model, "max_length", 0)
        if context_length:
            if trained_ctx and trained_ctx > 0:
                self.model.max_length = min(int(context_length), int(trained_ctx))
            else:
                self.model.max_length = int(context_length)

        self.max_new_tokens = int(max_new_tokens)
        self.sampling_kwargs = {
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "min_p": min_p,
            "repetition_penalty": float(repetition_penalty),
        }
        self.logits_processor = logits_processor
        self.stop_ids = list(self._default_stop_ids())
        self.prefix_cache = (
            PrefixKVCache(max_entries=prefix_cache_max_entries, min_prefix_tokens=prefix_cache_min_tokens)
            if enable_prefix_cache
            else None
        )

    @property
    def prefix_cache_hits(self):
        return 0 if self.prefix_cache is None else self.prefix_cache.hits

    @property
    def prefix_cache_misses(self):
        return 0 if self.prefix_cache is None else self.prefix_cache.misses

    def clear_prefix_cache(self):
        if self.prefix_cache is not None:
            self.prefix_cache.clear()

    def _can_prefix_cache(self, prompt_ids):
        if self.prefix_cache is None or self.prefix_cache.max_entries <= 0:
            return False
        if prompt_ids.dim() != 2 or prompt_ids.size(0) != 1 or prompt_ids.size(1) <= self.prefix_cache.min_prefix_tokens:
            return False
        if (
            getattr(self.model, "window_size", None) is not None
            or getattr(self.model, "duo_heads_mask", None) is not None
            or getattr(self.model, "token_merger", None) is not None
            or getattr(self.model, "use_dmc", False)
        ):
            return False
        blocks = getattr(self.model, "blocks", None)
        if not blocks:
            return False
        for b in blocks:
            raw = getattr(b, "_orig_mod", b)
            attn = getattr(raw, "self_attention", None)
            if not isinstance(attn, MultiHeadSelfAttention) or getattr(attn, "dmc", None) is not None:
                return False
        pad_id = getattr(self.model, "pad_id", None)
        if pad_id is not None and bool((prompt_ids == pad_id).any().item()):
            return False
        return True

    def _is_qwen(self):
        return isinstance(self.tokenizer, QwenTokenizer)

    def _default_stop_ids(self):
        if self._is_qwen():
            return [self.tokenizer.pad_id, self.tokenizer.eos_id, self.tokenizer.im_end_id]
        return [self.tokenizer.eos_id, self.tokenizer.assistant_end_id]

    def _render(self, messages):
        if self._is_qwen():
            prompt = ""
            for m in messages:
                role = (m.get("role") or "user").strip()
                content = (m.get("content") or "").strip()
                prompt += f"{self.tokenizer.control.im_start}{role}\n{content}{self.tokenizer.control.im_end}\n"
            prompt += f"{self.tokenizer.control.im_start}assistant\n"
            return prompt
        lines = []
        for m in messages:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            lines.append(f"<{role}>{content}</{role}>")
        return "".join(lines) + "<assistant>"

    def _encode_messages(self, messages):
        import torch

        if self._is_qwen():
            ids = self.tokenizer.format_messages(messages, add_generation_prompt=True)
            return torch.tensor([ids], dtype=torch.long, device=self.device)
        return build_prompt(self.tokenizer, self._render(messages), self.device)

    def _trim_messages_to_budget(self, messages, eff_max):
        max_ctx = getattr(self.model, "max_length", None)
        if not max_ctx or max_ctx <= 0 or len(messages) <= 1:
            return messages
        reserve = min(int(eff_max), max(64, int(max_ctx) // 4))
        max_prompt = max(32, int(max_ctx) - reserve)
        trimmed = [dict(m) for m in messages]
        has_sys = bool(trimmed and trimmed[0].get("role") == "system")
        while len(trimmed) > (2 if has_sys else 1) and self.count_tokens(trimmed) > max_prompt:
            trimmed.pop(1 if has_sys else 0)
        return trimmed

    def _fit_prompt_and_budget(self, prompt_ids, eff_max):
        import torch

        max_ctx = getattr(self.model, "max_length", None)
        if not max_ctx or max_ctx <= 0:
            return prompt_ids, eff_max
        reserve = min(int(eff_max), max(64, int(max_ctx) // 4))
        max_prompt = max(16, int(max_ctx) - reserve)
        seq_len = int(prompt_ids.size(1))
        if seq_len > max_prompt:
            keep_head = max(8, max_prompt // 3)
            keep_tail = max(8, max_prompt - keep_head)
            prompt_ids = torch.cat(
                [prompt_ids[:, :keep_head], prompt_ids[:, seq_len - keep_tail:]],
                dim=1,
            )
            seq_len = int(prompt_ids.size(1))
        allowed_new = max(1, min(int(eff_max), int(max_ctx) - seq_len))
        return prompt_ids, allowed_new

    def _processor_for_tools(self, tool_specs):
        if self.logits_processor is not None:
            return self.logits_processor
        if tool_specs and self._is_qwen():
            return AtomicToolSchemaProcessor(self.tokenizer, tool_specs=tool_specs)
        return None

    def count_tokens(self, text_or_messages):
        if isinstance(text_or_messages, list):
            if self._is_qwen():
                return len(self.tokenizer.format_messages(text_or_messages, add_generation_prompt=True))
            return len(self.tokenizer.encode(self._render(text_or_messages), add_sos_eos=False))
        return len(self.tokenizer.encode(str(text_or_messages), add_sos_eos=False))

    def chat_with_options(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None, tool_specs=None):
        eff_temp = self.sampling_kwargs["temperature"] if temperature is None else float(temperature)
        eff_top_p = self.sampling_kwargs["top_p"] if top_p is None else float(top_p)
        req_max = self.max_new_tokens if max_tokens is None else int(max_tokens)
        trimmed = self._trim_messages_to_budget(messages, req_max)
        prompt_ids, gen_max = self._fit_prompt_and_budget(self._encode_messages(trimmed), req_max)
        proc = self._processor_for_tools(tool_specs)
        use_cache = self._can_prefix_cache(prompt_ids)
        prefix_len, past_keys, past_values = (0, None, None)
        kv_out = {} if use_cache else None
        if use_cache:
            prefix_len, past_keys, past_values = self.prefix_cache.match(prompt_ids[0].tolist(), device=prompt_ids.device)
        gen_ids = generate(
            self.model,
            self.tokenizer,
            prompt_ids,
            max_new_tokens=gen_max,
            temperature=eff_temp,
            top_k=self.sampling_kwargs["top_k"],
            top_p=eff_top_p,
            min_p=self.sampling_kwargs["min_p"],
            repetition_penalty=self.sampling_kwargs["repetition_penalty"],
            stop_ids=self.stop_ids,
            logits_processor=proc,
            no_repeat_ngram_size=8,
            repeat_cycle_limit=3,
            past_keys=past_keys,
            past_values=past_values,
            prefix_len=prefix_len,
            kv_out=kv_out,
        )
        if kv_out and "past_keys" in kv_out:
            self.prefix_cache.put(kv_out["token_ids"], kv_out["past_keys"], kv_out["past_values"])
        text = self.tokenizer.decode(gen_ids, skip_special=True)
        if stop:
            for s in stop:
                if s and s in text:
                    text = text.split(s, 1)[0]
        return text

    def stream_chat(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None, tool_specs=None):
        eff_temp = self.sampling_kwargs["temperature"] if temperature is None else float(temperature)
        eff_top_p = self.sampling_kwargs["top_p"] if top_p is None else float(top_p)
        req_max = self.max_new_tokens if max_tokens is None else int(max_tokens)
        trimmed = self._trim_messages_to_budget(messages, req_max)
        prompt_ids, gen_max = self._fit_prompt_and_budget(self._encode_messages(trimmed), req_max)
        proc = self._processor_for_tools(tool_specs)
        use_cache = self._can_prefix_cache(prompt_ids)
        prefix_len, past_keys, past_values = (0, None, None)
        kv_out = {} if use_cache else None
        if use_cache:
            prefix_len, past_keys, past_values = self.prefix_cache.match(prompt_ids[0].tolist(), device=prompt_ids.device)
        gen = generate_events(
            self.model,
            self.tokenizer,
            prompt_ids,
            max_new_tokens=gen_max,
            temperature=eff_temp,
            top_k=self.sampling_kwargs["top_k"],
            top_p=eff_top_p,
            min_p=self.sampling_kwargs["min_p"],
            repetition_penalty=self.sampling_kwargs["repetition_penalty"],
            stop_ids=self.stop_ids,
            logits_processor=proc,
            no_repeat_ngram_size=8,
            repeat_cycle_limit=3,
            past_keys=past_keys,
            past_values=past_values,
            prefix_len=prefix_len,
            kv_out=kv_out,
        )
        acc_ids = []
        prev_text = ""
        turn_stop = set(self.stop_ids)
        try:
            for kind, tok_id, cname in gen:
                if int(tok_id) in turn_stop:
                    continue
                acc_ids.append(tok_id)
                cur_text = self.tokenizer.decode(acc_ids, skip_special=False) if self._is_qwen() else self.tokenizer.decode(acc_ids, skip_special=True)
                if stop and any(s in cur_text for s in stop if s):
                    for s in stop:
                        if s and s in cur_text:
                            cur_text = cur_text.split(s, 1)[0]
                    rem = cur_text[len(prev_text):]
                    if rem:
                        yield rem
                    break
                delta = cur_text[len(prev_text):]
                if delta:
                    prev_text = cur_text
                    yield delta
        finally:
            gen.close()
            if kv_out and "past_keys" in kv_out:
                self.prefix_cache.put(kv_out["token_ids"], kv_out["past_keys"], kv_out["past_values"])
