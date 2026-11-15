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
