import hashlib
import struct

import torch

from .sampling import apply_repetition_penalty, apply_sampling


def _digest(parent, tokens):
    h = hashlib.sha256(parent)
    h.update(b"".join(struct.pack("<q", t) for t in tokens))
    return h.digest()


class PagedPrefixCache:
    def __init__(self, num_layers, kv_heads, head_dim, page_size=16, dtype=torch.float32, max_pages=None):
        self.num_layers = num_layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = dtype
        self.max_pages = max_pages

        self._pages = {}
        self.stats = {
            "lookups": 0,
            "token_hits": 0,
            "pages_stored": 0,
            "pages_evicted": 0,
        }

    def clear(self):
        self._pages = {}
        self.stats = {
            "lookups": 0,
            "token_hits": 0,
            "pages_stored": 0,
            "pages_evicted": 0,
        }

    def _page_digests(self, token_ids):
        n_pages = len(token_ids) // self.page_size
        digests = []
        parent = b""
        for p in range(n_pages):
            page_tokens = token_ids[p * self.page_size:(p + 1) * self.page_size]
            parent = _digest(parent, page_tokens)
            digests.append(parent)
        return digests

    def lookup(self, token_ids, device=None):
        self.stats["lookups"] += 1

        digests = self._page_digests(token_ids)
        hit_pages = []
        for d in digests:
            if d in self._pages:
                hit_pages.append(d)
            else:
                break

        if not hit_pages:
            return 0, None, None

        self.stats["token_hits"] += len(hit_pages) * self.page_size

        keys = [[] for _ in range(self.num_layers)]
        values = [[] for _ in range(self.num_layers)]

        for d in hit_pages:
            page = self._pages[d]
            for layer in range(self.num_layers):
                keys[layer].append(page["keys"][layer])
                values[layer].append(page["values"][layer])

        keys = [torch.cat(k, dim=2) for k in keys]
        values = [torch.cat(v, dim=2) for v in values]

        if device is not None:
            keys = [k.to(device) for k in keys]
            values = [v.to(device) for v in values]

        return len(hit_pages) * self.page_size, keys, values

    def store(self, token_ids, keys, values):
        n_pages = len(token_ids) // self.page_size
        if n_pages == 0:
            return

        digests = self._page_digests(token_ids)
        seq_len = keys[0].size(2)

        for p in range(n_pages):
            d = digests[p]
            if d in self._pages:
                continue

            start = p * self.page_size
            end = start + self.page_size
            if end > seq_len:
                continue

            self._pages[d] = {
                "keys": [
                    keys[layer][:, :, start:end, :].detach().to("cpu").clone()
                    for layer in range(self.num_layers)
                ],
                "values": [
                    values[layer][:, :, start:end, :].detach().to("cpu").clone()
                    for layer in range(self.num_layers)
                ],
            }
            self.stats["pages_stored"] += 1

            if self.max_pages is not None and len(self._pages) > self.max_pages:
                oldest = next(iter(self._pages))
                del self._pages[oldest]
                self.stats["pages_evicted"] += 1

    @property
    def num_pages(self):
        return len(self._pages)

    def cache_pages(self):
        return list(self._pages.values())

    def cache_bytes(self):
        total = 0
        for page in self._pages.values():
            for layer in range(self.num_layers):
                total += page["keys"][layer].numel() * page["keys"][layer].element_size()
                total += page["values"][layer].numel() * page["values"][layer].element_size()
        return total


class PrefixedGenerator:
    def __init__(self, model, tokenizer, page_size=16, max_pages=None):
        if model.window_size is not None:
            raise ValueError(
                "prefix caching requires dense attention (window_size=None); "
                "sliding-window KV eviction breaks absolute positions"
            )

        self.model = model
        self.tokenizer = tokenizer
        self.cache = PagedPrefixCache(
            num_layers=len(model.blocks),
            kv_heads=model.blocks[0].self_attention.kv_heads,
            head_dim=model.blocks[0].self_attention.head_dim,
            page_size=page_size,
            max_pages=max_pages,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids,
        max_new_tokens=100,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        min_p=None,
        repetition_penalty=1.2,
        stop_ids=None,
        logits_processor=None,
    ):
        device = prompt_ids.device
        self.model.eval()

        stop = {self.tokenizer.eos_id} | set(stop_ids or ())

        token_ids = prompt_ids[0].tolist()

        cached_len, past_keys, past_values = self.cache.lookup(token_ids, device=prompt_ids.device)

        if cached_len >= len(token_ids):
            cached_len = ((len(token_ids) - 1) // self.cache.page_size) * self.cache.page_size
            if cached_len > 0 and past_keys is not None:
                past_keys = [k[:, :, :cached_len] for k in past_keys]
                past_values = [v[:, :, :cached_len] for v in past_values]
            else:
                past_keys = past_values = None

        if cached_len > 0 and past_keys is not None:
            suffix = prompt_ids[:, cached_len:]
            logits, past_keys, past_values = self.model(
                suffix, past_keys=past_keys, past_values=past_values
            )
        else:
            logits, past_keys, past_values = self.model(prompt_ids)

        self.cache.store(token_ids, past_keys, past_values)

        next_logits = logits[:, -1, :]

        generated = []

        for _ in range(max_new_tokens):
            step_logits = next_logits.clone()
            step_logits[:, self.tokenizer.pad_id] = -float("inf")

            gen_tensor = (
                torch.tensor([generated], dtype=torch.long, device=device)
                if generated
                else torch.zeros((1, 0), dtype=torch.long, device=device)
            )
            step_logits = apply_repetition_penalty(step_logits, gen_tensor, repetition_penalty)

            if logits_processor is not None:
                step_logits = logits_processor(generated, step_logits)

            token = apply_sampling(step_logits, temperature, top_k, top_p, min_p)
            token_id = token.item()

            if token_id in stop:
                break

            generated.append(token_id)

            logits, past_keys, past_values = self.model(
                token, past_keys=past_keys, past_values=past_values
            )
            next_logits = logits[:, -1, :]

        return generated


def predict_with_cache(
    model,
    tokenizer,
    text,
    device,
    generator=None,
    **kwargs,
):
    if generator is None:
        generator = PrefixedGenerator(model, tokenizer)

    ids = tokenizer.encode(text.strip(), add_sos_eos=False)
    prompt = torch.tensor(
        [[tokenizer.sos_id] + ids], dtype=torch.long, device=device
    )

    out = generator.generate(prompt, **kwargs)

    return tokenizer.decode(out)
