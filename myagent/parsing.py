import json

ACTION_TYPES = ("tool", "tools", "final")


def json_candidates(text):
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for j in range(i, len(text)):
            c = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    yield text[i:j + 1]
                    break


def normalize_action(action):
    if action.get("type") in ACTION_TYPES:
        return action
    if "calls" in action:
        return dict(action, type="tools")
    if "tool" in action:
        return dict(action, type="tool")
    if "content" in action or "answer" in action:
        normalized = dict(action, type="final")
        if "content" not in normalized:
            normalized["content"] = normalized.get("answer", "")
        return normalized
    return action


def extract_action(text):
    fallback = None
    for candidate in json_candidates(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        action = normalize_action(parsed)
        if action.get("type") in ACTION_TYPES:
            return action
        if fallback is None:
            fallback = action
    if fallback is not None:
        return fallback
    raise ValueError(f"no JSON action object found in model output: {text[:400]!r}")
