from .jsonconstrain import JsonPrefixMachine


def decision_schema(tool_names):
    names = sorted(tool_names)
    tool_kind = {"enum": names} if names else {"type": "string"}

    call = {
        "type": "object",
        "properties": {
            "tool": tool_kind,
            "arguments": {"type": "object"},
        },
        "required": ["tool", "arguments"],
        "additionalProperties": False,
    }

    single = {
        "type": "object",
        "properties": {
            "type": {"const": "tool"},
            "tool": tool_kind,
            "arguments": {"type": "object"},
        },
        "required": ["type", "tool", "arguments"],
        "additionalProperties": False,
    }

    multi = {
        "type": "object",
        "properties": {
            "type": {"const": "tools"},
            "calls": {"type": "array", "items": call, "minItems": 1},
        },
        "required": ["type", "calls"],
        "additionalProperties": False,
    }

    final = {
        "type": "object",
        "properties": {
            "type": {"const": "final"},
            "content": {"type": "string"},
        },
        "required": ["type", "content"],
        "additionalProperties": False,
    }

    return {"anyOf": [single, multi, final]}


class _Trie:
    def __init__(self):
        self.children = {}

    def insert(self, key, token_id):
        node = self.children
        for byte in key:
            node = node.setdefault(byte, {})
        node.setdefault(-1, []).append(token_id)


class GrammarMask:
    def __init__(self, schema, tokenizer, max_extra=64, cache_limit=8192):
        self.machine = JsonPrefixMachine(schema)
        self.tokenizer = tokenizer
        self.max_extra = max_extra
        self.cache_limit = cache_limit
        self.eos_id = getattr(tokenizer, "eos_id", None)
        self._cache = {}
        self._trie = _Trie()
        self._decoded = {}
        self._plains = []

        specials = set(getattr(tokenizer, "special_ids", ()) or ())
        for token_id in range(tokenizer.vocab_size):
            if token_id in specials:
                self._decoded[token_id] = b""
                continue
            raw = self._decode(token_id)
            self._decoded[token_id] = raw
            if raw:
                self._trie.insert(raw, token_id)
                self._plains.append(token_id)
        self._plain_set = frozenset(self._plains)

    def _decode(self, token_id):
        single = getattr(self.tokenizer, "id_to_byte", {}).get(token_id)
        if single is not None:
            return bytes([single])
        try:
            text = self.tokenizer.decode([token_id], skip_special=False)
        except Exception:
            return b""
        return text.encode("utf-8") if text else b""

    def allowed_ids(self, state):
        cached = self._cache.get(state)
        if cached is not None:
            return cached

        if self.machine.allowed_bytes(state) is None:
            out = set(self._plain_set)
        else:
            out = set()
            for byte, child in self._trie.children.items():
                grown = self.machine.feed_byte(state, byte)
                if grown is not None:
                    self._search(child, grown, 1, out)

        if self.eos_id is not None and self.machine.complete(state):
            out.add(self.eos_id)

        result = frozenset(out)
        if len(self._cache) < self.cache_limit:
            self._cache[state] = result
        return result

    def _search(self, node, state, depth, out):
        ids = node.get(-1)
        if ids:
            out.update(ids)
        if depth >= self.max_extra:
            return
        for byte, child in node.items():
            if byte == -1:
                continue
            grown = self.machine.feed_byte(state, byte)
            if grown is not None:
                self._search(child, grown, depth + 1, out)


def _flatten(generated):
    ids = generated.tolist() if hasattr(generated, "tolist") else list(generated)
    if ids and isinstance(ids[0], (list, tuple)):
        return list(ids[0])
    return ids


def grammar_processor(mask):
    session = {"consumed": 0, "state": mask.machine.initial(), "prefix": []}

    def processor(generated, logits):
        ids = _flatten(generated)
        consumed = session["consumed"]

        if consumed <= len(ids) and session["prefix"] == ids[:consumed]:
            state = session["state"]
            start = consumed
        else:
            state = mask.machine.initial()
            start = 0

        for token_id in ids[start:]:
            state = mask.machine.feed(state, mask._decoded.get(token_id, b""))
            if state is None:
                session["consumed"] = 0
                session["state"] = mask.machine.initial()
                session["prefix"] = []
                return logits

        session["consumed"] = len(ids)
        session["state"] = state
        session["prefix"] = list(ids)

        allowed = mask.allowed_ids(state)
        blocked = [t for t in range(logits.size(-1)) if t not in allowed]
        if blocked:
            logits[..., blocked] = -float("inf")
        return logits

    return processor


def torch_grammar_mask(schema, tokenizer, **kwargs):
    return grammar_processor(GrammarMask(schema, tokenizer, **kwargs))
