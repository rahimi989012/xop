import json
import re
import torch


class JsonGrammar:
    def __init__(self, required_keys=None, allowed_types=None):
        self.required_keys = list(required_keys) if required_keys else []
        self.allowed_types = list(allowed_types) if allowed_types else ["tool", "final"]

    def is_valid_prefix(self, text):
        s = text.strip()
        if not s:
            return True
        if s[0] != "{":
            return False

        brace_count = 0
        in_string = False
        escape = False

        for ch in s:
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    brace_count += 1
                elif ch == "}":
                    brace_count -= 1
                    if brace_count < 0:
                        return False

        return True

    def is_complete(self, text):
        s = text.strip()
        if not s or s[0] != "{" or s[-1] != "}":
            return False
        try:
            val = json.loads(s)
            if not isinstance(val, dict):
                return False
            for rk in self.required_keys:
                if rk not in val:
                    return False
            if "type" in val and self.allowed_types:
                if val["type"] not in self.allowed_types:
                    return False
            return True
        except Exception:
            return False


class GrammarLogitsProcessor:
    def __init__(self, tokenizer, grammar=None):
        self.tokenizer = tokenizer
        self.grammar = grammar or JsonGrammar()
        self._cache = {}

    def __call__(self, generated_ids, logits):
        if not generated_ids:
            cur_text = ""
        else:
            cur_text = self.tokenizer.decode(generated_ids)

        if self.grammar.is_complete(cur_text):
            mask = torch.full_like(logits, -float("inf"))
            mask[:, self.tokenizer.eos_id] = 0.0
            return logits + mask

        s_clean = cur_text.lstrip()
        if not s_clean:
            allowed_tokens = self._tokens_starting_with("{")
            mask = torch.full_like(logits, -float("inf"))
            for t_id in allowed_tokens:
                mask[:, t_id] = 0.0
            return logits + mask

        return logits

    def _tokens_starting_with(self, prefix):
        if prefix in self._cache:
            return self._cache[prefix]
        matching = []
        for i in range(self.tokenizer.vocab_size):
            try:
                dec = self.tokenizer.decode([i])
                if dec.strip().startswith(prefix):
                    matching.append(i)
            except Exception:
                continue
        self._cache[prefix] = matching
        return matching


class ToolCallGrammar(JsonGrammar):
    def __init__(self, valid_tools=None):
        super().__init__(required_keys=["type"], allowed_types=["tool", "final"])
        self.valid_tools = list(valid_tools) if valid_tools else []

    def is_complete(self, text):
        if not super().is_complete(text):
            return False
        try:
            val = json.loads(text.strip())
            if val.get("type") == "tool":
                if "tool" not in val or "arguments" not in val:
                    return False
                if self.valid_tools and val["tool"] not in self.valid_tools:
                    return False
            elif val.get("type") == "final":
                if "content" not in val:
                    return False
            return True
        except Exception:
            return False


def _json_prefix_ok(s):
    if not s:
        return True
    if not s.lstrip().startswith("{"):
        return False
    brace = 0
    bracket = 0
    in_str = False
    esc = False
    for ch in s.lstrip():
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace < 0:
                return False
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
            if bracket < 0:
                return False
    return True


class AtomicToolSchemaProcessor:
    def __init__(self, tokenizer, tool_specs=None, top_k_candidates=128):
        self.tokenizer = tokenizer
        self.specs = list(tool_specs or [])
        self.specs_by_name = {s["name"]: s for s in self.specs if s.get("name")}
        self.allowed_names = list(self.specs_by_name.keys())
        self.top_k_candidates = top_k_candidates
        self.tool_start_id = getattr(tokenizer, "tool_call_start_id", 151657)
        self.tool_end_id = getattr(tokenizer, "tool_call_end_id", 151658)
        self.eos_id = getattr(tokenizer, "eos_id", 151645)
        self._tok_str = {}

    def _piece(self, tid):
        if tid not in self._tok_str:
            self._tok_str[tid] = self.tokenizer.decode([tid], skip_special=False)
        return self._tok_str[tid]

    def _is_valid_tool_json(self, s):
        try:
            obj = json.loads(s.strip())
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        name = obj.get("name")
        if not name or (self.allowed_names and name not in self.allowed_names):
            return False
        args = obj.get("arguments")
        if not isinstance(args, dict):
            return False
        spec = self.specs_by_name.get(name) or {}
        req = (spec.get("parameters") or {}).get("required") or []
        return all(k in args for k in req)

    def _prefix_valid(self, s):
        st = s.lstrip()
        if not st:
            return True
        if not _json_prefix_ok(st):
            return False
        m = re.match(r'^\{\s*"name"\s*:\s*"([^"\\]*)("?)', st)
        if m and self.allowed_names:
            partial_name, closed = m.group(1), m.group(2)
            if closed == '"':
                if partial_name not in self.allowed_names:
                    return False
                spec = self.specs_by_name.get(partial_name) or {}
                props = list(((spec.get("parameters") or {}).get("properties") or {}).keys())
                if props:
                    m_key = re.search(r'"arguments"\s*:\s*\{\s*"([^"\\]*)("?)$', st)
                    if m_key:
                        pk, kc = m_key.group(1), m_key.group(2)
                        if kc == '"' and pk not in props:
                            return False
                        if kc == "" and not any(p.startswith(pk) for p in props):
                            return False
            else:
                if not any(n.startswith(partial_name) for n in self.allowed_names):
                    return False
        return True

    def __call__(self, generated_ids, logits):
        if not generated_ids or self.tool_start_id not in generated_ids:
            return logits
        last_start = len(generated_ids) - 1 - generated_ids[::-1].index(self.tool_start_id)
        if self.tool_end_id in generated_ids[last_start + 1:]:
            return logits
        inner_ids = generated_ids[last_start + 1:]
        cur_text = self.tokenizer.decode(inner_ids, skip_special=False) if inner_ids else ""
        if self._is_valid_tool_json(cur_text):
            mask = torch.full_like(logits, -float("inf"))
            mask[:, self.tool_end_id] = 0.0
            return logits + mask

        k = min(self.top_k_candidates, logits.size(-1))
        top_vals, top_idx = torch.topk(logits[0], k)
        allowed = []
        for idx_t in top_idx.tolist():
            if idx_t in (self.tool_start_id, self.eos_id):
                continue
            if idx_t == self.tool_end_id:
                continue
            cand = cur_text + self._piece(idx_t)
            if self._prefix_valid(cand):
                allowed.append(idx_t)
        if not allowed:
            return logits
        mask = torch.full_like(logits, -float("inf"))
        for idx_t in allowed:
            mask[:, idx_t] = 0.0
        return logits + mask

