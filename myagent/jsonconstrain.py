WHITESPACE = frozenset(b" \t\n\r")
DIGITS = frozenset(b"0123456789")
NONZERO = frozenset(b"123456789")
HEXDIGITS = frozenset(b"0123456789abcdefABCDEF")
EXPONENT = frozenset(b"eE")
SIGNS = frozenset(b"+-")

QUOTE = 0x22
BACKSLASH = 0x5C

SIMPLE_ESCAPES = {
    0x22: b'"',
    0x5C: b"\\",
    0x2F: b"/",
    0x62: b"\b",
    0x66: b"\f",
    0x6E: b"\n",
    0x72: b"\r",
    0x74: b"\t",
}

NUMBER_COMPLETE = frozenset(("zero", "int", "frac", "expdigit"))

ALPHABET = tuple(range(256))

ANY = 0


def _number_step(state, byte, integer_only):
    if state == "start":
        if byte == 0x2D:
            return "neg"
        if byte == 0x30:
            return "zero"
        if byte in NONZERO:
            return "int"
        return None
    if state == "neg":
        if byte == 0x30:
            return "zero"
        if byte in NONZERO:
            return "int"
        return None
    if state == "zero":
        if integer_only:
            return None
        if byte == 0x2E:
            return "dot"
        if byte in EXPONENT:
            return "exp"
        return None
    if state == "int":
        if byte in DIGITS:
            return "int"
        if integer_only:
            return None
        if byte == 0x2E:
            return "dot"
        if byte in EXPONENT:
            return "exp"
        return None
    if state == "dot":
        return "frac" if byte in DIGITS else None
    if state == "frac":
        if byte in DIGITS:
            return "frac"
        if byte in EXPONENT:
            return "exp"
        return None
    if state == "exp":
        if byte in SIGNS:
            return "expsign"
        if byte in DIGITS:
            return "expdigit"
        return None
    if state == "expsign":
        return "expdigit" if byte in DIGITS else None
    if state == "expdigit":
        return "expdigit" if byte in DIGITS else None
    return None


class _Compiler:
    def __init__(self):
        self.nodes = [None]
        self._cache = {}

    def finalize(self):
        parts = (
            ("string", None),
            ("number", False),
            ("boolean",),
            ("null",),
            ("object", {}, frozenset(), ANY),
            ("array", ANY, 0, None),
        )
        self.nodes[ANY] = ("union", tuple(self.add(part) for part in parts))

    def add(self, node):
        key = repr(node)
        found = self._cache.get(key)
        if found is None:
            found = len(self.nodes)
            self.nodes.append(node)
            self._cache[key] = found
        return found

    def value(self, schema):
        if not isinstance(schema, dict) or not schema:
            return ANY

        for key in ("anyOf", "oneOf"):
            subs = schema.get(key)
            if isinstance(subs, list) and subs:
                return self.union([self.value(s) for s in subs])

        kind = schema.get("type")
        if isinstance(kind, (list, tuple)):
            if not kind:
                return ANY
            return self.union([self.value(dict(schema, type=k)) for k in kind])

        if "const" in schema:
            return self.literal([schema["const"]])
        if "enum" in schema:
            return self.literal(list(schema["enum"]))

        if kind == "object" or (kind is None and "properties" in schema):
            return self.object(schema)
        if kind == "array" or (kind is None and "items" in schema):
            return self.array(schema)
        if kind == "string":
            return self.add(("string", None))
        if kind == "integer":
            return self.add(("number", True))
        if kind == "number":
            return self.add(("number", False))
        if kind == "boolean":
            return self.add(("boolean",))
        if kind == "null":
            return self.add(("null",))
        return ANY

    def union(self, ids):
        flat = []
        for node_id in ids:
            if node_id == ANY:
                return ANY
            node = self.nodes[node_id]
            if node[0] == "union":
                flat.extend(node[1])
            else:
                flat.append(node_id)
        unique = tuple(dict.fromkeys(flat))
        if len(unique) == 1:
            return unique[0]
        return self.add(("union", unique))

    def literal(self, values):
        strings = tuple(sorted({v.encode("utf-8") for v in values if isinstance(v, str)}))
        ids = []
        if strings:
            ids.append(self.add(("string", strings)))
        kinds = {type(v) for v in values}
        if bool in kinds:
            ids.append(self.add(("boolean",)))
        if any(isinstance(v, int) and not isinstance(v, bool) for v in values):
            ids.append(self.add(("number", True)))
        if any(isinstance(v, float) for v in values):
            ids.append(self.add(("number", False)))
        if any(v is None for v in values):
            ids.append(self.add(("null",)))
        if not ids:
            return ANY
        return ids[0] if len(ids) == 1 else self.add(("union", tuple(ids)))

    def object(self, schema):
        props = schema.get("properties")
        props = props if isinstance(props, dict) else {}
        prop_ids = {name: self.value(sub) for name, sub in props.items()}
        required = schema.get("required")
        required = frozenset(required) if isinstance(required, (list, tuple)) else frozenset()
        extra = schema.get("additionalProperties", True)
        if extra is True:
            extra_id = ANY
        elif isinstance(extra, dict):
            extra_id = self.value(extra)
        else:
            extra_id = None
        return self.add(("object", prop_ids, required, extra_id))

    def array(self, schema):
        items = schema.get("items")
        item_id = self.value(items) if isinstance(items, dict) else ANY
        low = schema.get("minItems")
        high = schema.get("maxItems")
        return self.add((
            "array",
            item_id,
            low if isinstance(low, int) else 0,
            high if isinstance(high, int) else None,
        ))


def _alternatives(nodes, node_id):
    node = nodes[node_id]
    return node[1] if node[0] == "union" else (node_id,)


def _string_ok(node, partial):
    enum = node[1]
    return enum is None or partial is None or partial in enum


def _string_extend(node, partial, addition):
    if partial is None:
        return True, None
    enum = node[1]
    grown = partial + addition
    if enum is None:
        return True, grown
    for value in enum:
        if value.startswith(grown):
            return True, grown
    return False, None


def _open_value(nodes, node_id, byte):
    out = []
    for alt in _alternatives(nodes, node_id):
        node = nodes[alt]
        kind = node[0]
        if kind == "any":
            out.extend(_open_any(byte))
        elif kind == "object" and byte == 0x7B:
            out.append(("o0", alt, frozenset()))
        elif kind == "array" and byte == 0x5B:
            out.append(("a0", alt, 0))
        elif kind == "string" and byte == QUOTE:
            out.append(("s", alt, b"" if node[1] is not None else None))
        elif kind == "number" and (byte == 0x2D or byte in DIGITS):
            state = _number_step("start", byte, node[1])
            if state is not None:
                out.append(("n", alt, state))
        elif kind == "boolean" and byte in (0x74, 0x66):
            word = b"true" if byte == 0x74 else b"false"
            out.append(("l", alt, word, 1))
        elif kind == "null" and byte == 0x6E:
            out.append(("l", alt, b"null", 1))
    return out


def _open_any(byte):
    if byte == 0x7B:
        return [("o0", ANY, frozenset())]
    if byte == 0x5B:
        return [("a0", ANY, 0)]
    if byte == QUOTE:
        return [("s", ANY, None)]
    if byte == 0x2D or byte in DIGITS:
        state = _number_step("start", byte, False)
        if state is not None:
            return [("n", ANY, state)]
    if byte == 0x74:
        return [("l", ANY, b"true", 1)]
    if byte == 0x66:
        return [("l", ANY, b"false", 1)]
    if byte == 0x6E:
        return [("l", ANY, b"null", 1)]
    return []


def _required_met(nodes, node_id, seen):
    return nodes[node_id][2] <= seen


def _key_candidates(nodes, node_id, seen):
    return tuple(k.encode("utf-8") for k in nodes[node_id][1] if k not in seen)


def _step(nodes, stack, byte):
    if not stack:
        return [stack] if byte in WHITESPACE else []

    top = stack[-1]
    rest = stack[:-1]
    tag = top[0]

    if tag == "v":
        if byte in WHITESPACE:
            return [stack]
        return [rest + (frame,) for frame in _open_value(nodes, top[1], byte)]

    if tag in ("o0", "ok"):
        if byte in WHITESPACE:
            return [stack]
        if byte == QUOTE:
            return [rest + (("okey", top[1], top[2], b""),)]
        if byte == 0x7D and tag == "o0" and _required_met(nodes, top[1], top[2]):
            return [rest]
        return []

    if tag == "okey":
        node_id, seen, partial = top[1], top[2], top[3]
        node = nodes[node_id]
        props, extra_id = node[1], node[3]
        if byte == QUOTE:
            name = partial.decode("utf-8", errors="replace")
            if name in seen:
                return []
            if name in props or extra_id is not None:
                return [rest + (("ocolon", node_id, seen, name),)]
            return []
        if byte < 0x20 or byte == BACKSLASH:
            return []
        grown = partial + bytes([byte])
        if extra_id is not None and not props:
            return [rest + (("okey", node_id, seen, grown),)]
        if any(candidate.startswith(grown) for candidate in _key_candidates(nodes, node_id, seen)):
            return [rest + (("okey", node_id, seen, grown),)]
        return []

    if tag == "ocolon":
        if byte in WHITESPACE:
            return [stack]
        if byte != 0x3A:
            return []
        node_id, seen, key = top[1], top[2], top[3]
        node = nodes[node_id]
        value_id = node[1].get(key)
        if value_id is None:
            value_id = node[3]
        return [rest + (("oend", node_id, seen | {key}), ("v", value_id))]

    if tag == "oend":
        if byte in WHITESPACE:
            return [stack]
        if byte == 0x2C:
            return [rest + (("ok", top[1], top[2]),)]
        if byte == 0x7D and _required_met(nodes, top[1], top[2]):
            return [rest]
        return []

    if tag in ("a0", "aval"):
        if byte in WHITESPACE:
            return [stack]
        node_id, count = top[1], top[2]
        low, high = nodes[node_id][2], nodes[node_id][3]
        if byte == 0x5D and tag == "a0" and count >= low:
            return [rest]
        if high is not None and count >= high:
            return []
        grown = rest + (("aend", node_id, count + 1), ("v", nodes[node_id][1]))
        return _step(nodes, grown, byte)

    if tag == "aend":
        if byte in WHITESPACE:
            return [stack]
        node_id, count = top[1], top[2]
        low, high = nodes[node_id][2], nodes[node_id][3]
        if byte == 0x2C:
            if high is not None and count >= high:
                return []
            return [rest + (("aval", node_id, count),)]
        if byte == 0x5D and count >= low:
            return [rest]
        return []

    if tag == "s":
        node_id, partial = top[1], top[2]
        if byte == QUOTE:
            return [rest] if _string_ok(nodes[node_id], partial) else []
        if byte == BACKSLASH:
            return [rest + (("se", node_id, partial),)]
        if byte < 0x20:
            return []
        ok, grown = _string_extend(nodes[node_id], partial, bytes([byte]))
        return [rest + (("s", node_id, grown),)] if ok else []

    if tag == "se":
        node_id, partial = top[1], top[2]
        if byte in SIMPLE_ESCAPES:
            ok, grown = _string_extend(nodes[node_id], partial, SIMPLE_ESCAPES[byte])
            return [rest + (("s", node_id, grown),)] if ok else []
        if byte == 0x75:
            return [rest + (("su", node_id, partial, b""),)]
        return []

    if tag == "su":
        node_id, partial, hexpart = top[1], top[2], top[3]
        if byte not in HEXDIGITS:
            return []
        grown_hex = hexpart + bytes([byte])
        if len(grown_hex) < 4:
            return [rest + (("su", node_id, partial, grown_hex),)]
        code = int(grown_hex.decode("ascii"), 16)
        if 0xD800 <= code <= 0xDFFF:
            return [] if partial is None else [rest + (("s", node_id, partial),)]
        ok, grown = _string_extend(nodes[node_id], partial, chr(code).encode("utf-8"))
        return [rest + (("s", node_id, grown),)] if ok else []

    if tag == "n":
        node_id, state = top[1], top[2]
        grown = _number_step(state, byte, nodes[node_id][1])
        if grown is not None:
            return [rest + (("n", node_id, grown),)]
        if state in NUMBER_COMPLETE:
            return _step(nodes, rest, byte)
        return []

    if tag == "l":
        node_id, word, pos = top[1], top[2], top[3]
        if pos < len(word) and byte == word[pos]:
            if pos + 1 == len(word):
                return [rest]
            return [rest + (("l", node_id, word, pos + 1),)]
        return []

    return []


def _stack_complete(stack):
    if not stack:
        return True
    if len(stack) == 1 and stack[0][0] == "n":
        return stack[0][2] in NUMBER_COMPLETE
    return False


def _free_keys(nodes, frame):
    node = nodes[frame[1]]
    return not node[1] and node[3] is not None


def _open_text(nodes, stack):
    if not stack:
        return False
    top = stack[-1]
    if top[0] in ("s", "se", "su") and top[2] is None:
        return True
    return top[0] == "okey" and top[3] == b"" and _free_keys(nodes, top)


class JsonPrefixMachine:
    def __init__(self, schema):
        self._compiler = _Compiler()
        self.root = self._compiler.value(schema)
        self._compiler.finalize()
        self._bytes_cache = {}
        self._text_cache = {}

    @property
    def nodes(self):
        return self._compiler.nodes

    def initial(self):
        return frozenset([(("v", self.root),)])

    def feed_byte(self, state, byte):
        grown = set()
        for stack in state:
            grown.update(_step(self.nodes, stack, byte))
        return frozenset(grown) if grown else None

    def feed(self, state, data):
        for byte in data:
            state = self.feed_byte(state, byte)
            if state is None:
                return None
        return state

    def accepts(self, data):
        return self.feed(self.initial(), data) is not None

    def complete(self, state):
        return any(_stack_complete(stack) for stack in state)

    def matches(self, data):
        state = self.feed(self.initial(), data)
        return state is not None and self.complete(state)

    def _candidates(self, state):
        names = set()
        for stack in state:
            if not stack:
                continue
            top = stack[-1]
            if top[0] == "okey":
                node = self.nodes[top[1]]
                seen, partial = top[2], top[3]
                for name in node[1]:
                    if name not in seen and name.encode("utf-8").startswith(partial):
                        names.add(name.encode("utf-8"))
            elif top[0] == "s":
                enum = self.nodes[top[1]][1]
                partial = top[2]
                if enum is not None:
                    for value in enum:
                        if partial is None or value.startswith(partial):
                            names.add(value)
        return names

    def allowed_bytes(self, state):
        if any(_open_text(self.nodes, stack) for stack in state):
            return None
        cached = self._bytes_cache.get(state)
        if cached is None:
            cached = frozenset(b for b in ALPHABET if self.feed_byte(state, b) is not None)
            self._bytes_cache[state] = cached
        return cached

    def candidate_words(self, state):
        cached = self._text_cache.get(state)
        if cached is None:
            cached = frozenset(self._candidates(state))
            self._text_cache[state] = cached
        return cached

    def allowed_text(self, text):
        state = self.feed(self.initial(), text.encode("utf-8"))
        if state is None:
            return frozenset()
        return self.candidate_words(state)
