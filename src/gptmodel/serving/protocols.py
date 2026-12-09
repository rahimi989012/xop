import ast
import json
import re

import jiter
import json_repair

from ..tokenization.control_tokens import DEFAULT_CONTROL_TOKENS

_HOLD_TAGS = (
    "<think>",
    "</think>",
    DEFAULT_CONTROL_TOKENS.think_start,
    DEFAULT_CONTROL_TOKENS.think_end,
    "<tool_call>",
    "</tool_call>",
    "<toolcall>",
    "</toolcall>",
    "<tools>",
    "</tools>",
    "<function_call>",
    "</function_call>",
    "<functioncall>",
    "</functioncall>",
    DEFAULT_CONTROL_TOKENS.endoftext,
    DEFAULT_CONTROL_TOKENS.im_end,
    DEFAULT_CONTROL_TOKENS.im_start,
)

_TOOL_OPEN_TAGS = ("<tool_call>", "<toolcall>", "<tools>", "<function_call>", "<functioncall>")
_TOOL_TAG_BLOCK_RE = re.compile(
    r"<(tool_call|toolcall|tools|function_call|functioncall)\b[^>]*>\s*(.*?)\s*</\1>",
    flags=re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_TOOL_TAG_RE = re.compile(
    r"<(tool_call|toolcall|tools|function_call|functioncall)\b[^>]*>(.*)$",
    flags=re.DOTALL | re.IGNORECASE,
)
_ANY_TOOL_TAG_RE = re.compile(
    r"</?(?:tool_call|toolcall|tools|function_call|functioncall|tool_response)\b[^>]*>|<\|(?:endoftext|im_end|im_start|tool_response)\|>|</\|tool_response\|>",
    flags=re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(
    r"(?:<think>|<\|\s*think\s*\|>)(.*?)(?:</think>|</\|\s*think\s*\|>)",
    flags=re.DOTALL,
)
_SYSTEM_REMINDER_RE = re.compile(
    r"<system-reminder\b[^>]*>(.*?)</system-reminder>",
    flags=re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_SYSTEM_REMINDER_RE = re.compile(
    r"<system-reminder\b[^>]*>.*$",
    flags=re.DOTALL | re.IGNORECASE,
)


def trailing_tag_prefix_len(buf):
    max_len = min(len(buf), 16)
    low = buf.lower()
    for size in range(max_len, 0, -1):
        tail = low[-size:]
        for tag in _HOLD_TAGS:
            if tag.startswith(tail):
                return size
    return 0


def first_tool_open_pos(text):
    low = text.lower()
    positions = [low.find(tag) for tag in _TOOL_OPEN_TAGS if tag in low]
    return min(positions) if positions else -1


_RAW_TOOL_JSON_RE = re.compile(r'\{\s*(?:["\'](?:name|tool)["\']\s*:|["\']type["\']\s*:\s*["\']tool["\'])')


def split_streaming_tool_prefix(buf, has_tools=False):
    tag_pos = first_tool_open_pos(buf)
    if tag_pos >= 0:
        return "tool", tag_pos
    if has_tools:
        m = _RAW_TOOL_JSON_RE.search(buf)
        if m:
            return "tool", m.start()
        brace_idx = buf.rfind("{")
        if brace_idx >= 0 and len(buf) - brace_idx < 32:
            tail = buf[brace_idx:]
            if "}" not in tail and "\n" not in tail:
                return "hold_from", brace_idx
    hold = trailing_tag_prefix_len(buf)
    return "text", max(0, len(buf) - hold)


def strip_tool_tags(text):
    return _ANY_TOOL_TAG_RE.sub("", text)


def _strip_system_reminders(text):
    if not text or "<system-reminder" not in text.lower():
        return text

    def _keep_or_drop(match):
        inner = match.group(1) or ""
        low = inner.lower()
        if len(inner) > 200 or "skills are available" in low or "skill tool" in low:
            return ""
        return match.group(0)

    cleaned = _SYSTEM_REMINDER_RE.sub(_keep_or_drop, text)
    cleaned = _UNCLOSED_SYSTEM_REMINDER_RE.sub("", cleaned).strip()
    return cleaned


def _compact_system_text(sys_txt, has_tools=False):
    sys_txt = _strip_system_reminders(sys_txt)
    limit = 2400 if has_tools else 3600
    if len(sys_txt) > limit:
        head = 1200 if has_tools else 1800
        tail = 900 if has_tools else 1200
        return sys_txt[:head].rstrip() + "\n...\n" + sys_txt[-tail:].lstrip()
    return sys_txt


def _flatten_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return _strip_system_reminders(content)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                cleaned = _strip_system_reminders(item)
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    cleaned = _strip_system_reminders(str(item.get("text", "")))
                    if cleaned:
                        parts.append(cleaned)
                elif itype == "thinking":
                    parts.append(f"{DEFAULT_CONTROL_TOKENS.think_start}\n{item.get('thinking', '')}\n{DEFAULT_CONTROL_TOKENS.think_end}")
                elif itype in ("image", "input_image"):
                    parts.append("[image]")
                elif "content" in item:
                    parts.append(_flatten_text(item["content"]))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return _strip_system_reminders(str(content.get("text") or content.get("content") or json.dumps(content)))
    return _strip_system_reminders(str(content))


def normalize_tool_specs(tools):
    normalized = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            normalized.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        else:
            name = t.get("name") or t.get("type", "")
            desc = t.get("description", "")
            params = t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}}
            if name:
                normalized.append({
                    "name": name,
                    "description": desc,
                    "parameters": params,
                })
    return [t for t in normalized if t["name"]]


def _compact_schema(params):
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}}
    props = params.get("properties")
    compact_props = {}
    if isinstance(props, dict):
        for k, v in props.items():
            if isinstance(v, dict):
                item = {}
                if "type" in v:
                    item["type"] = v["type"]
                if "enum" in v:
                    item["enum"] = v["enum"]
                compact_props[k] = item or {"type": "string"}
            else:
                compact_props[k] = {"type": "string"}
    out = {"type": params.get("type", "object"), "properties": compact_props}
    if params.get("required"):
        out["required"] = list(params["required"])
    return out


def _tools_system_block(tools):
    specs = normalize_tool_specs(tools)
    if not specs:
        return ""
    max_desc = 100 if len(specs) > 6 else 200
    lines = ["# Available functions (JSON):"]
    for s in specs:
        desc = s.get("description") or ""
        if isinstance(desc, str):
            first_line = desc.strip().splitlines()[0] if desc.strip() else ""
            desc = first_line[:max_desc].rstrip() + ("..." if len(first_line) > max_desc else "")
        entry = {
            "name": s["name"],
            "description": desc,
            "parameters": _compact_schema(s.get("parameters")),
        }
        lines.append(json.dumps(entry, separators=(",", ":")))
    lines.extend([
        "",
        "Tool-use rules:",
        "- If the user asks a how-to, greeting, explanation, or general question that does not ask to inspect/edit local files or run a command, reply directly in plain text WITHOUT calling any tool.",
        "- Never call planning-only tools (such as EnterPlanMode) when the user asks to write, edit, test, or run code; invoke Read, Glob, Grep, Write, Edit, or Bash directly.",
        f"- Only invoke a function when executing an action on the workspace is needed, wrapped inside {DEFAULT_CONTROL_TOKENS.tool_call_start}{{\"name\": \"<exact_function_name>\", \"arguments\": {{...}}}}{DEFAULT_CONTROL_TOKENS.tool_call_end}.",
        "- Use exact function names and exact parameter keys from that function's parameters.",
    ])
    return "\n".join(lines)


def _format_tool_calls_text(calls):
    chunks = []
    for tc in calls or []:
        if not isinstance(tc, dict):
            continue
        if isinstance(tc.get("function"), dict):
            name = tc["function"].get("name", "")
            args = tc["function"].get("arguments", "{}")
        else:
            name = tc.get("name", "")
            args = tc.get("input", tc.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        chunks.append(
            f"{DEFAULT_CONTROL_TOKENS.tool_call_start}\n"
            f"{json.dumps({'name': name, 'arguments': args})}\n"
            f"{DEFAULT_CONTROL_TOKENS.tool_call_end}"
        )
    return "\n".join(chunks)


def tools_enabled(body, key="tools"):
    tc = body.get("tool_choice")
    if tc == "none" or (isinstance(tc, dict) and tc.get("type") == "none"):
        return False
    return bool(body.get(key) or (key == "tools" and body.get("functions")))


def openai_chat_to_internal(body):
    messages = []
    tools_raw = (body.get("tools") or body.get("functions")) if tools_enabled(body) else None
    tool_block = _tools_system_block(tools_raw)
    has_system = False

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        if role in ("system", "developer"):
            txt = _compact_system_text(_flatten_text(m.get("content")), has_tools=bool(tool_block))
            if tool_block and not has_system:
                txt = (txt + "\n\n" + tool_block).strip()
                has_system = True
            messages.append({"role": "system", "content": txt})
        elif role == "assistant":
            txt = _flatten_text(m.get("content"))
            tc_txt = _format_tool_calls_text(m.get("tool_calls"))
            combined = "\n".join(p for p in (txt, tc_txt) if p).strip()
            messages.append({"role": "assistant", "content": combined})
        elif role == "tool":
            call_id = m.get("tool_call_id", "")
            res = _flatten_text(m.get("content"))
            messages.append({
                "role": "tool",
                "content": f"{DEFAULT_CONTROL_TOKENS.tool_response_start}\n{json.dumps({'tool_call_id': call_id, 'content': res})}\n{DEFAULT_CONTROL_TOKENS.tool_response_end}",
            })
        else:
            messages.append({"role": "user", "content": _flatten_text(m.get("content"))})

    if tool_block and not has_system:
        messages.insert(0, {"role": "system", "content": tool_block})
    return messages


def anthropic_to_internal(body):
    messages = []
    tools_raw = body.get("tools") if tools_enabled(body) else None
    tool_block = _tools_system_block(tools_raw)
    sys_txt = _compact_system_text(_flatten_text(body.get("system")), has_tools=bool(tool_block))
    sys_combined = "\n\n".join(p for p in (sys_txt, tool_block) if p).strip()
    if sys_combined:
        messages.append({"role": "system", "content": sys_combined})

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": _strip_system_reminders(content)})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": _flatten_text(content)})
            continue

        parts = []
        for blk in content:
            if not isinstance(blk, dict):
                parts.append(_strip_system_reminders(str(blk)))
                continue
            btype = blk.get("type")
            if btype == "text":
                cleaned = _strip_system_reminders(str(blk.get("text", "")))
                if cleaned:
                    parts.append(cleaned)
            elif btype == "thinking":
                parts.append(f"{DEFAULT_CONTROL_TOKENS.think_start}\n{blk.get('thinking', '')}\n{DEFAULT_CONTROL_TOKENS.think_end}")
            elif btype == "tool_use":
                parts.append(
                    f"{DEFAULT_CONTROL_TOKENS.tool_call_start}\n"
                    f"{json.dumps({'name': blk.get('name', ''), 'arguments': blk.get('input', {})})}\n"
                    f"{DEFAULT_CONTROL_TOKENS.tool_call_end}"
                )
            elif btype == "tool_result":
                tid = blk.get("tool_use_id", "")
                res = _flatten_text(blk.get("content"))
                parts.append(
                    f"{DEFAULT_CONTROL_TOKENS.tool_response_start}\n"
                    f"{json.dumps({'tool_use_id': tid, 'content': res})}\n"
                    f"{DEFAULT_CONTROL_TOKENS.tool_response_end}"
                )
            elif btype == "image":
                parts.append("[image]")
        messages.append({"role": role, "content": "\n".join(p for p in parts if p)})
    return messages


def responses_to_internal(body, prev_messages=None):
    messages = list(prev_messages or [])
    tools_raw = body.get("tools") if tools_enabled(body) else None
    tool_block = _tools_system_block(tools_raw)
    inst = _compact_system_text(_flatten_text(body.get("instructions")), has_tools=bool(tool_block))
    sys_combined = "\n\n".join(p for p in (inst, tool_block) if p).strip()
    if sys_combined and not (messages and messages[0].get("role") == "system"):
        messages.insert(0, {"role": "system", "content": sys_combined})

    inp = body.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": _strip_system_reminders(inp)})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                itype = item.get("type", "message")
                if itype in ("reasoning", "item_reference", "compaction"):
                    continue
                if itype == "function_call":
                    args = item.get("arguments", "{}")
                    try:
                        args = json.loads(args) if isinstance(args, str) else args
                    except Exception:
                        pass
                    messages.append({
                        "role": "assistant",
                        "content": f"{DEFAULT_CONTROL_TOKENS.tool_call_start}\n{json.dumps({'name': item.get('name', ''), 'arguments': args})}\n{DEFAULT_CONTROL_TOKENS.tool_call_end}",
                    })
                elif itype == "function_call_output":
                    cid = item.get("call_id", "")
                    out = _flatten_text(item.get("output"))
                    messages.append({
                        "role": "tool",
                        "content": f"{DEFAULT_CONTROL_TOKENS.tool_response_start}\n{json.dumps({'call_id': cid, 'output': out})}\n{DEFAULT_CONTROL_TOKENS.tool_response_end}",
                    })
                else:
                    role = item.get("role", "user")
                    if role == "developer":
                        role = "system"
                    messages.append({"role": role, "content": _flatten_text(item.get("content"))})
    return messages


def _extract_think(text):
    m = _THINK_BLOCK_RE.search(text)
    if not m:
        return None, text
    thinking = m.group(1).strip()
    cleaned = (text[:m.start()] + text[m.end():]).strip()
    return thinking, cleaned


def _extract_dict_objects(val):
    if isinstance(val, dict):
        return [val]
    if isinstance(val, list):
        return [item for item in val if isinstance(item, dict)]
    return []


_GLAIVE_SINGLE_QUOTE_RE = re.compile(
    r'''^\{\s*["\'](?:name|tool)["\']\s*:\s*["\']([^"\']+)["\']\s*,\s*["\'](?:arguments|input)["\']\s*:\s*\'(.*)\'\s*\}$''',
    flags=re.DOTALL,
)


def safe_json_loads(raw_inner, partial=False):
    s = strip_tool_tags(raw_inner or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s, strict=False)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m_glaive = _GLAIVE_SINGLE_QUOTE_RE.match(s)
    if m_glaive:
        inner_args = safe_json_loads(m_glaive.group(2), partial=partial)
        return {"name": m_glaive.group(1), "arguments": inner_args if inner_args is not None else {}}
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    repaired_esc = re.sub(r'\\(?=["},\]\s])', r'\\\\', s)
    repaired_esc = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', repaired_esc)
    if repaired_esc != s:
        try:
            obj = json.loads(repaired_esc, strict=False)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    if partial:
        try:
            obj = jiter.from_json(s.encode("utf-8"), partial_mode="trailing-strings")
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    try:
        objs = _extract_dict_objects(json_repair.loads(s))
        if objs:
            return objs[0]
    except Exception:
        pass
    return None


def _norm_key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _find_tool_spec(raw_name, allowed_specs):
    if not allowed_specs:
        return None
    by_exact = {s["name"]: s for s in allowed_specs}
    by_norm = {_norm_key(s["name"]): s for s in allowed_specs}
    return by_exact.get(raw_name) or by_norm.get(_norm_key(raw_name))


def resolve_tool_call(raw_name, args, allowed_specs):
    if not isinstance(args, dict):
        args = {}
    name = str(raw_name or "").strip()
    if not name:
        return None, None
    if _norm_key(name) in ("speak", "reply", "final", "finalanswer", "message", "respond"):
        msg = args.get("message") or args.get("content") or args.get("text") or args.get("response")
        if isinstance(msg, str) and msg.strip():
            return None, msg.strip()
    if not allowed_specs:
        return {"name": name, "arguments": args}, None
    spec = _find_tool_spec(name, allowed_specs)
    if spec is None:
        return None, None
    params = spec.get("parameters") or {}
    props = params.get("properties") or {}
    if props and isinstance(args, dict):
        props_norm = {_norm_key(k): k for k in props}
        allow_extra = bool(params.get("additionalProperties", False))
        aligned = {}
        extra = {}
        for k, v in args.items():
            if k in props:
                aligned[k] = v
            else:
                nk = props_norm.get(_norm_key(k))
                if nk:
                    aligned[nk] = v
                elif allow_extra:
                    extra[k] = v
        if allow_extra:
            aligned.update(extra)
        if not aligned and args:
            req = params.get("required") or list(props.keys())
            if req:
                first_str = next((v for v in args.values() if isinstance(v, str) and v.strip()), None)
                if first_str is not None:
                    aligned[req[0]] = first_str
        args = aligned
    return {"name": spec["name"], "arguments": args}, None


def _parse_tool_payload(raw_inner, allowed_specs=None, allow_partial_noarg=False):
    obj = safe_json_loads(raw_inner, partial=allow_partial_noarg)
    if not isinstance(obj, dict):
        return None, None
    raw_name = obj.get("name") or obj.get("tool")
    if not raw_name:
        return None, None
    has_args = "arguments" in obj or "input" in obj
    if not has_args:
        spec = _find_tool_spec(str(raw_name).strip(), allowed_specs)
        if not (spec is not None and not ((spec.get("parameters") or {}).get("required") or [])):
            return None, None
    args = obj.get("arguments", obj.get("input", {}))
    if isinstance(args, str):
        parsed_args = safe_json_loads(args, partial=allow_partial_noarg)
        args = parsed_args if parsed_args is not None else {}
    return resolve_tool_call(raw_name, args, allowed_specs)


def parse_tool_calls(text, allow_raw_json=False, allowed_specs=None):
    calls = []
    spans = []
    extra_text = []

    for m in _TOOL_TAG_BLOCK_RE.finditer(text):
        resolved, msg_fallback = _parse_tool_payload(m.group(2), allowed_specs=allowed_specs)
        if resolved is not None:
            calls.append(resolved)
        elif msg_fallback:
            extra_text.append(msg_fallback)
        spans.append((m.start(), m.end()))

    if spans:
        parts = []
        last = 0
        for s, e in spans:
            if s > last:
                parts.append(text[last:s])
            last = e
        if last < len(text):
            parts.append(text[last:])
        remainder = strip_tool_tags("".join(parts)).strip()
        if extra_text and not remainder:
            remainder = "\n".join(extra_text)
        return calls, remainder

    m_unclosed = _UNCLOSED_TOOL_TAG_RE.search(text)
    if m_unclosed:
        resolved, msg_fallback = _parse_tool_payload(
            m_unclosed.group(2),
            allowed_specs=allowed_specs,
            allow_partial_noarg=True,
        )
        prefix = strip_tool_tags(text[:m_unclosed.start()]).strip()
        if resolved is not None:
            return [resolved], prefix
        if msg_fallback:
            return [], (prefix + "\n" + msg_fallback).strip()
        return [], prefix

    if allow_raw_json:
        cands = [text.strip()] + [text[m.start():] for m in _RAW_TOOL_JSON_RE.finditer(text)]
        for idx, cand in enumerate(cands):
            resolved, msg_fallback = _parse_tool_payload(
                cand,
                allowed_specs=allowed_specs,
                allow_partial_noarg=(idx == 0),
            )
            if resolved is not None:
                return [resolved], ""
            if msg_fallback:
                return [], msg_fallback

    return [], strip_tool_tags(text).strip()


def parse_model_output(raw_text, has_tools=False, allowed_specs=None):
    thinking, body = _extract_think(raw_text)
    calls, remainder = parse_tool_calls(body, allow_raw_json=has_tools, allowed_specs=allowed_specs)
    return {"thinking": thinking, "tool_calls": calls, "text": remainder}
