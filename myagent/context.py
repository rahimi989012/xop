import json

CHARS_PER_TOKEN = 4

DEFAULT_LAST_RESULT_BUDGET = 12000
DEFAULT_RESULT_BUDGET = 3000
DEFAULT_ARG_BUDGET = 600
DEFAULT_TOTAL_BUDGET = 32000
DEFAULT_RECENT_FULL = 6

BRIEF_ARG_BUDGET = 80
BRIEF_RESULT_BUDGET = 160


def estimate_tokens(text):
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def truncate_middle(text, limit):
    if limit <= 0 or len(text) <= limit:
        return text
    template = "\n...[{} chars elided]...\n"
    reserve = len(template.format(len(text)))
    keep = limit - reserve
    if keep <= 0:
        return template.format(len(text)).strip()
    head = (keep * 2) // 3
    tail = keep - head
    marker = template.format(len(text) - keep)
    if tail <= 0:
        return text[:head] + marker
    return text[:head] + marker + text[-tail:]


def format_value(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def format_arguments(arguments, limit=DEFAULT_ARG_BUDGET):
    if not arguments:
        return ""
    parts = []
    for key, value in arguments.items():
        text = format_value(value)
        if len(text) > limit:
            parts.append(f"{key}=<{len(text)} chars>")
        else:
            parts.append(f"{key}={text!r}")
    return ", ".join(parts)


def format_result(result, limit=DEFAULT_RESULT_BUDGET):
    if isinstance(result, dict):
        if not result:
            return "{}"
        share = max(200, limit // len(result))
        lines = [f"{k}: {truncate_middle(format_value(v), share)}" for k, v in result.items()]
        return truncate_middle("\n".join(lines), limit)
    if isinstance(result, (list, tuple)):
        if not result:
            return "(empty)"
        return truncate_middle("\n".join(format_value(v) for v in result), limit)
    return truncate_middle(format_value(result), limit)


class TranscriptRenderer:
    def __init__(
        self, result_budget=DEFAULT_RESULT_BUDGET, arg_budget=DEFAULT_ARG_BUDGET,
        total_budget=DEFAULT_TOTAL_BUDGET, recent_full=DEFAULT_RECENT_FULL,
        last_result_budget=DEFAULT_LAST_RESULT_BUDGET,
    ):
        self.total_budget = total_budget
        self.result_budget = min(result_budget, total_budget)
        self.last_result_budget = min(last_result_budget, total_budget)
        self.arg_budget = arg_budget
        self.recent_full = recent_full

    @classmethod
    def fit(cls, context_tokens, transcript_share=0.5):
        total = max(1000, int(context_tokens * CHARS_PER_TOKEN * transcript_share))
        return cls(
            total_budget=total,
            last_result_budget=max(600, total // 2),
            result_budget=max(300, total // 8),
            arg_budget=max(120, total // 40),
        )

    def _full(self, index, obs, budget):
        args = format_arguments(obs.get("arguments") or {}, self.arg_budget)
        result = format_result(obs.get("result"), budget)
        return f"[{index}] {obs.get('tool')}({args})\nresult: {result}"

    def _brief(self, index, obs):
        args = format_arguments(obs.get("arguments") or {}, BRIEF_ARG_BUDGET)
        result = format_result(obs.get("result"), BRIEF_RESULT_BUDGET).replace("\n", " ")
        return f"[{index}] {obs.get('tool')}({args}) -> {result}"

    def render(self, observations):
        if not observations:
            return "(no steps taken yet)"
        last = len(observations) - 1
        cut = max(0, len(observations) - self.recent_full)
        blocks = [self._brief(i + 1, o) for i, o in enumerate(observations[:cut])]
        for i, o in enumerate(observations[cut:]):
            index = cut + i
            budget = self.last_result_budget if index == last else self.result_budget
            blocks.append(self._full(index + 1, o, budget))

        kept = []
        used = 0
        for block in reversed(blocks):
            cost = len(block) + 1
            if kept and used + cost > self.total_budget:
                kept.append(f"[... {len(blocks) - len(kept)} earlier steps omitted ...]")
                break
            kept.append(block)
            used += cost
        return "\n".join(reversed(kept))
