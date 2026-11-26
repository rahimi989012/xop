import argparse
import gc
import inspect
import json
import queue
import socket
import sys
import threading
import time
import traceback
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .engine import ModelEngine
from .protocols import (
    anthropic_to_internal,
    first_tool_open_pos,
    normalize_tool_specs,
    openai_chat_to_internal,
    parse_model_output,
    responses_to_internal,
    strip_tool_tags,
    tools_enabled,
    trailing_tag_prefix_len,
)


def _new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


class ModelAPIService:
    def __init__(self, backend, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None):
        self.backend = backend
        self.model_id = model_id
        self.api_key = api_key
        self._lock = threading.Lock()
        self.responses_store = {}
        self.responses_messages = {}
        self._accepts_tool_specs = "tool_specs" in inspect.signature(backend.chat_with_options).parameters
        self._stream_accepts_tool_specs = "tool_specs" in inspect.signature(backend.stream_chat).parameters

    def _save_response(self, resp_id, payload, conv_messages):
        if len(self.responses_store) >= 200:
            oldest = next(iter(self.responses_store))
            self.responses_store.pop(oldest, None)
            self.responses_messages.pop(oldest, None)
        self.responses_store[resp_id] = payload
        self.responses_messages[resp_id] = conv_messages

    def _release_vram(self, force=False):
        try:
            import torch
            if torch.cuda.is_available():
                if force or (torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 268435456):
                    gc.collect()
                    torch.cuda.empty_cache()
        except Exception:
            pass

    def _run_chat(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None, tool_specs=None):
        with self._lock:
            try:
                input_tokens = self.backend.count_tokens(messages)
                kwargs = {
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "stop": stop,
                }
                if self._accepts_tool_specs:
                    kwargs["tool_specs"] = tool_specs
                raw = self.backend.chat_with_options(messages, **kwargs)
                output_tokens = self.backend.count_tokens([{"role": "assistant", "content": raw}])
                return raw, input_tokens, output_tokens
            finally:
                self._release_vram(force=False)

    def _start_stream_worker(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None, tool_specs=None):
        q = queue.Queue()
        cancel_ev = threading.Event()

        def _worker():
            parts = []
            errored = False
            try:
                with self._lock:
                    in_tok = self.backend.count_tokens(messages)
                    q.put(("in_tok", in_tok))
                    kwargs = {
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                        "stop": stop,
                    }
                    if self._stream_accepts_tool_specs:
                        kwargs["tool_specs"] = tool_specs
                    gen = self.backend.stream_chat(messages, **kwargs)
                    try:
                        for ch in gen:
                            if cancel_ev.is_set():
                                break
                            if ch:
                                parts.append(ch)
                                q.put(("chunk", ch))
                    finally:
                        if hasattr(gen, "close"):
                            gen.close()
                    raw = "".join(parts)
                    out_tok = self.backend.count_tokens([{"role": "assistant", "content": raw}])
                    q.put(("done", (raw, in_tok, out_tok)))
            except Exception as e:
                errored = True
                q.put(("error", RuntimeError(str(e))))
            finally:
                self._release_vram(force=errored or cancel_ev.is_set())

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return q, cancel_ev

    def handle_models_list(self):
        return {
            "object": "list",
            "data": [{
                "id": self.model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }],
        }

    def handle_model_retrieve(self, model_id):
        if model_id != self.model_id:
            return None
        return {
            "id": self.model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local",
        }

    def handle_chat_completions(self, body):
        messages = openai_chat_to_internal(body)
        has_tools = tools_enabled(body)
        allowed_specs = normalize_tool_specs(body.get("tools") or body.get("functions")) if has_tools else []
        max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
        temperature = body.get("temperature")
        top_p = body.get("top_p")
        stop = body.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        model_name = body.get("model") or self.model_id
        cmpl_id = _new_id("chatcmpl")
        created = int(time.time())

        if body.get("stream"):
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

            def _iter_events():
                yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
                q, cancel_ev = self._start_stream_worker(
                    messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop, tool_specs=allowed_specs
                )
                buf = ""
                tool_mode = False
                json_hold = False
                streamed_any = False
                raw = ""
                in_tok = 0
                out_tok = 0
                try:
                    while True:
                        try:
                            kind, val = q.get(timeout=2.0)
                        except queue.Empty:
                            yield "__keepalive__"
                            continue
                        if kind == "in_tok":
                            in_tok = val
                        elif kind == "chunk":
                            if tool_mode:
                                continue
                            buf += val
                            tag_pos = first_tool_open_pos(buf)
                            if tag_pos >= 0:
                                tool_mode = True
                                before = buf[:tag_pos]
                                if before and before.strip():
                                    streamed_any = True
                                    yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"content": before}, "finish_reason": None}]}
                                buf = ""
                                continue
                            if not streamed_any and buf.strip() == "" and len(buf) < 16:
                                continue
                            if has_tools and not streamed_any and buf.lstrip().startswith("{") and len(buf) < 1024:
                                json_hold = True
                                continue
                            hold = trailing_tag_prefix_len(buf)
                            safe_len = len(buf) - hold
                            if safe_len > 0:
                                emit = buf[:safe_len]
                                buf = buf[safe_len:]
                                json_hold = False
                                streamed_any = True
                                yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"content": emit}, "finish_reason": None}]}
                        elif kind == "error":
                            raise val
                        elif kind == "done":
                            raw, in_tok, out_tok = val
                            break

                    parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
                    if parsed["tool_calls"]:
                        for idx, tc in enumerate(parsed["tool_calls"]):
                            call_id = _new_id("call")
                            yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, "id": call_id, "type": "function", "function": {"name": tc["name"], "arguments": ""}}]}, "finish_reason": None}]}
                            yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": idx, "function": {"arguments": json.dumps(tc["arguments"])}}]}, "finish_reason": None}]}
                        finish_reason = "tool_calls"
                    else:
                        if buf and not tool_mode and not json_hold:
                            rem = strip_tool_tags(buf)
                            if rem:
                                streamed_any = True
                                yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}]}
                        elif not streamed_any:
                            fallback = parsed["text"] or strip_tool_tags(raw).strip() or raw.strip() or "Done."
                            yield {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {"content": fallback}, "finish_reason": None}]}
                        finish_reason = "stop"

                    final_chunk = {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
                    if include_usage:
                        final_chunk["usage"] = {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok}
                    yield final_chunk
                finally:
                    cancel_ev.set()

            return True, _iter_events()

        raw, in_tok, out_tok = self._run_chat(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop, tool_specs=allowed_specs
        )
        parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
        if parsed["tool_calls"]:
            tool_calls = [
                {
                    "id": _new_id("call"),
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                }
                for tc in parsed["tool_calls"]
            ]
            msg = {"role": "assistant", "content": parsed["text"] or None, "tool_calls": tool_calls}
            finish_reason = "tool_calls"
        else:
            text_out = parsed["text"] or strip_tool_tags(raw).strip() or raw.strip() or "Done."
            msg = {"role": "assistant", "content": text_out}
            finish_reason = "length" if (max_tokens and out_tok >= int(max_tokens)) else "stop"

        return False, {
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok},
        }

    def _build_response_payload(self, resp_id, created_at, body, prev_id, model_name, max_tokens, temperature, top_p, raw, in_tok, out_tok, has_tools, allowed_specs):
        parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
        output_items = []
        output_text = ""

        if parsed["tool_calls"]:
            for tc in parsed["tool_calls"]:
                output_items.append({
                    "id": _new_id("fc"),
                    "type": "function_call",
                    "status": "completed",
                    "call_id": _new_id("call"),
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"]),
                })
        else:
            output_text = parsed["text"] or strip_tool_tags(raw).strip() or raw.strip() or "Done."
            output_items.append({
                "id": _new_id("msg"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": output_text, "annotations": []}],
            })

        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        return {
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "instructions": body.get("instructions"),
            "max_output_tokens": max_tokens,
            "model": model_name,
            "output": output_items,
            "output_text": output_text,
            "parallel_tool_calls": True,
            "previous_response_id": prev_id,
            "temperature": temperature if temperature is not None else 1.0,
            "top_p": top_p if top_p is not None else 1.0,
            "usage": usage,
        }

    def handle_responses(self, body):
        prev_id = body.get("previous_response_id")
        prev_msgs = self.responses_messages.get(prev_id) if prev_id else None
        messages = responses_to_internal(body, prev_messages=prev_msgs)
        has_tools = tools_enabled(body)
        allowed_specs = normalize_tool_specs(body.get("tools")) if has_tools else []
        max_tokens = body.get("max_output_tokens")
        temperature = body.get("temperature")
        top_p = body.get("top_p")
        model_name = body.get("model") or self.model_id
        resp_id = _new_id("resp")
        created_at = int(time.time())

        if not body.get("stream"):
            raw, in_tok, out_tok = self._run_chat(
                messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, tool_specs=allowed_specs
            )
            payload = self._build_response_payload(
                resp_id, created_at, body, prev_id, model_name, max_tokens, temperature, top_p, raw, in_tok, out_tok, has_tools, allowed_specs
            )
            self._save_response(resp_id, payload, messages + [{"role": "assistant", "content": raw}])
            return False, payload

        def _iter_events():
            base_resp = {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "error": None,
                "incomplete_details": None,
                "instructions": body.get("instructions"),
                "max_output_tokens": max_tokens,
                "model": model_name,
                "output": [],
                "output_text": "",
                "parallel_tool_calls": True,
                "previous_response_id": prev_id,
                "temperature": temperature if temperature is not None else 1.0,
                "top_p": top_p if top_p is not None else 1.0,
            }
            yield ("response.created", {"type": "response.created", "response": dict(base_resp, status="created")})
            yield ("response.in_progress", {"type": "response.in_progress", "response": base_resp})

            q, cancel_ev = self._start_stream_worker(
                messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, tool_specs=allowed_specs
            )
            buf = ""
            tool_mode = False
            json_hold = False
            msg_item_id = _new_id("msg")
            msg_opened = False
            emitted_parts = []
            raw = ""
            in_tok = 0
            out_tok = 0

            def _open_msg():
                nonlocal msg_opened
                if msg_opened:
                    return []
                msg_opened = True
                init_msg = {"id": msg_item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                part = {"type": "output_text", "text": "", "annotations": []}
                return [
                    ("response.output_item.added", {"type": "response.output_item.added", "output_index": 0, "item": init_msg}),
                    ("response.content_part.added", {"type": "response.content_part.added", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "part": part}),
                ]

            try:
                while True:
                    try:
                        kind, val = q.get(timeout=2.0)
                    except queue.Empty:
                        yield ("__keepalive__", None)
                        continue
                    if kind == "in_tok":
                        in_tok = val
                    elif kind == "chunk":
                        if tool_mode:
                            continue
                        buf += val
                        tag_pos = first_tool_open_pos(buf)
                        if tag_pos >= 0:
                            tool_mode = True
                            before = buf[:tag_pos]
                            if before and before.strip():
                                for ev in _open_msg():
                                    yield ev
                                emitted_parts.append(before)
                                yield ("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": before})
                            buf = ""
                            continue
                        if not msg_opened and buf.strip() == "" and len(buf) < 16:
                            continue
                        if has_tools and not msg_opened and buf.lstrip().startswith("{") and len(buf) < 1024:
                            json_hold = True
                            continue
                        hold = trailing_tag_prefix_len(buf)
                        safe_len = len(buf) - hold
                        if safe_len > 0:
                            emit = buf[:safe_len]
                            buf = buf[safe_len:]
                            json_hold = False
                            for ev in _open_msg():
                                yield ev
                            emitted_parts.append(emit)
                            yield ("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": emit})
                    elif kind == "error":
                        raise val
                    elif kind == "done":
                        raw, in_tok, out_tok = val
                        break

                payload = self._build_response_payload(
                    resp_id, created_at, body, prev_id, model_name, max_tokens, temperature, top_p, raw, in_tok, out_tok, has_tools, allowed_specs
                )
                self._save_response(resp_id, payload, messages + [{"role": "assistant", "content": raw}])

                out_idx = 0
                has_fc = any(it["type"] == "function_call" for it in payload["output"])
                if msg_opened or not has_fc:
                    if not msg_opened and not has_fc:
                        for ev in _open_msg():
                            yield ev
                    if buf and not tool_mode and not json_hold:
                        rem = strip_tool_tags(buf)
                        if rem:
                            emitted_parts.append(rem)
                            yield ("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": rem})
                    final_txt = "".join(emitted_parts) or payload["output_text"]
                    if not emitted_parts and final_txt and not has_fc:
                        yield ("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "delta": final_txt})
                    if msg_opened:
                        part_done = {"type": "output_text", "text": final_txt, "annotations": []}
                        item_done = {"id": msg_item_id, "type": "message", "status": "completed", "role": "assistant", "content": [part_done]}
                        yield ("response.output_text.done", {"type": "response.output_text.done", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "text": final_txt})
                        yield ("response.content_part.done", {"type": "response.content_part.done", "item_id": msg_item_id, "output_index": 0, "content_index": 0, "part": part_done})
                        yield ("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": item_done})
                        out_idx = 1

                for item in payload["output"]:
                    if item["type"] == "function_call":
                        init_fc = dict(item, arguments="", status="in_progress")
                        yield ("response.output_item.added", {"type": "response.output_item.added", "output_index": out_idx, "item": init_fc})
                        yield ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "item_id": item["id"], "output_index": out_idx, "delta": item["arguments"]})
                        yield ("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "item_id": item["id"], "output_index": out_idx, "arguments": item["arguments"]})
                        yield ("response.output_item.done", {"type": "response.output_item.done", "output_index": out_idx, "item": item})
                        out_idx += 1

                yield ("response.completed", {"type": "response.completed", "response": payload})
            finally:
                cancel_ev.set()

        return True, _iter_events()

    def handle_get_response(self, resp_id):
        return self.responses_store.get(resp_id)

    def handle_anthropic_count_tokens(self, body):
        messages = anthropic_to_internal(body)
        n = self.backend.count_tokens(messages)
        return {"input_tokens": n}

    def handle_anthropic_messages(self, body):
        messages = anthropic_to_internal(body)
        has_tools = tools_enabled(body)
        allowed_specs = normalize_tool_specs(body.get("tools")) if has_tools else []
        max_tokens = body.get("max_tokens", 1024)
        temperature = body.get("temperature")
        top_p = body.get("top_p")
        stop_seqs = body.get("stop_sequences")
        model_name = body.get("model") or self.model_id
        msg_id = _new_id("msg")

        if body.get("stream"):
            def _iter_events():
                in_tok = self.backend.count_tokens(messages)
                start_msg = {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": in_tok, "output_tokens": 0},
                }
                yield ("message_start", {"type": "message_start", "message": start_msg})
                yield ("ping", {"type": "ping"})

                q, cancel_ev = self._start_stream_worker(
                    messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop_seqs, tool_specs=allowed_specs
                )
                buf = ""
                mode = "init"
                json_hold = False
                block_idx = 0
                open_block_type = None
                emitted_text = False
                raw = ""
                out_tok = 0

                def _advance_idx():
                    nonlocal block_idx
                    block_idx += 1

                def _ensure_block(btype):
                    nonlocal open_block_type, emitted_text
                    if open_block_type == btype:
                        return []
                    evs = []
                    if open_block_type is not None:
                        evs.append(("content_block_stop", {"type": "content_block_stop", "index": block_idx}))
                        _advance_idx()
                    open_block_type = btype
                    if btype == "thinking":
                        evs.append(("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}}))
                    else:
                        emitted_text = True
                        evs.append(("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}}))
                    return evs

                def _close_block():
                    nonlocal open_block_type
                    if open_block_type is None:
                        return []
                    ev = ("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    open_block_type = None
                    _advance_idx()
                    return [ev]

                try:
                    while True:
                        try:
                            kind, val = q.get(timeout=2.0)
                        except queue.Empty:
                            yield ("ping", {"type": "ping"})
                            continue
                        if kind == "in_tok":
                            in_tok = val
                        elif kind == "chunk":
                            if mode == "tool":
                                continue
                            buf += val
                            while buf:
                                if mode == "init":
                                    t_start_tag = "<|think|>" if "<|think|>" in buf else ("<think>" if "<think>" in buf else None)
                                    if t_start_tag is not None:
                                        pre, rest = buf.split(t_start_tag, 1)
                                        if pre.strip():
                                            for ev in _ensure_block("text"):
                                                yield ev
                                            yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": pre}})
                                            for ev in _close_block():
                                                yield ev
                                        mode = "thinking"
                                        buf = rest.lstrip("\n")
                                        continue
                                    tag_pos = first_tool_open_pos(buf)
                                    if tag_pos >= 0:
                                        pre = buf[:tag_pos]
                                        if pre.strip():
                                            for ev in _ensure_block("text"):
                                                yield ev
                                            yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": pre}})
                                            for ev in _close_block():
                                                yield ev
                                        mode = "tool"
                                        buf = ""
                                        break
                                    if buf.strip() == "" and len(buf) < 16:
                                        break
                                    if has_tools and buf.lstrip().startswith("{") and len(buf) < 1024:
                                        json_hold = True
                                        break
                                    hold = trailing_tag_prefix_len(buf)
                                    safe_len = len(buf) - hold
                                    if safe_len <= 0:
                                        break
                                    emit = buf[:safe_len]
                                    buf = buf[safe_len:]
                                    json_hold = False
                                    mode = "text"
                                    for ev in _ensure_block("text"):
                                        yield ev
                                    yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": emit}})
                                elif mode == "thinking":
                                    t_end_tag = "</|think|>" if "</|think|>" in buf else ("</think>" if "</think>" in buf else None)
                                    if t_end_tag is not None:
                                        pre, rest = buf.split(t_end_tag, 1)
                                        if pre:
                                            for ev in _ensure_block("thinking"):
                                                yield ev
                                            yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": pre.rstrip("\n")}})
                                        for ev in _close_block():
                                            yield ev
                                        mode = "text"
                                        buf = rest.lstrip("\n")
                                        continue
                                    hold = trailing_tag_prefix_len(buf)
                                    safe_len = len(buf) - hold
                                    if safe_len <= 0:
                                        break
                                    emit = buf[:safe_len]
                                    buf = buf[safe_len:]
                                    for ev in _ensure_block("thinking"):
                                        yield ev
                                    yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": emit}})
                                elif mode == "text":
                                    tag_pos = first_tool_open_pos(buf)
                                    if tag_pos >= 0:
                                        pre = buf[:tag_pos]
                                        if pre:
                                            for ev in _ensure_block("text"):
                                                yield ev
                                            yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": pre}})
                                        for ev in _close_block():
                                            yield ev
                                        mode = "tool"
                                        buf = ""
                                        break
                                    hold = trailing_tag_prefix_len(buf)
                                    safe_len = len(buf) - hold
                                    if safe_len <= 0:
                                        break
                                    emit = buf[:safe_len]
                                    buf = buf[safe_len:]
                                    for ev in _ensure_block("text"):
                                        yield ev
                                    yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": emit}})
                        elif kind == "error":
                            raise val
                        elif kind == "done":
                            raw, in_tok, out_tok = val
                            break

                    parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
                    if buf and mode != "tool" and not json_hold:
                        rem = strip_tool_tags(buf)
                        if rem:
                            btype = "thinking" if mode == "thinking" else "text"
                            for ev in _ensure_block(btype):
                                yield ev
                            if btype == "thinking":
                                yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": rem}})
                            else:
                                yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": rem}})
                    for ev in _close_block():
                        yield ev

                    if not emitted_text and not parsed["tool_calls"]:
                        fallback = parsed["text"] or parsed["thinking"] or strip_tool_tags(raw).strip() or raw.strip() or "Done."
                        for ev in _ensure_block("text"):
                            yield ev
                        yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": fallback}})
                        for ev in _close_block():
                            yield ev

                    for tc in parsed["tool_calls"]:
                        tid = _new_id("toolu")
                        yield ("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "tool_use", "id": tid, "name": tc["name"], "input": {}}})
                        yield ("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": json.dumps(tc["arguments"])}})
                        yield ("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        _advance_idx()

                    if parsed["tool_calls"]:
                        stop_reason = "tool_use"
                    elif max_tokens and out_tok >= int(max_tokens):
                        stop_reason = "max_tokens"
                    else:
                        stop_reason = "end_turn"

                    yield ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": out_tok}})
                    yield ("message_stop", {"type": "message_stop"})
                finally:
                    cancel_ev.set()

            return True, _iter_events()

        raw, in_tok, out_tok = self._run_chat(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop_seqs, tool_specs=allowed_specs
        )
        parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
        content_blocks = []
        if parsed["thinking"]:
            content_blocks.append({"type": "thinking", "thinking": parsed["thinking"]})
        if parsed["text"]:
            content_blocks.append({"type": "text", "text": parsed["text"]})
        elif not parsed["tool_calls"]:
            content_blocks.append({"type": "text", "text": parsed["thinking"] or strip_tool_tags(raw).strip() or raw.strip() or "Done."})
        for tc in parsed["tool_calls"]:
            content_blocks.append({
                "type": "tool_use",
                "id": _new_id("toolu"),
                "name": tc["name"],
                "input": tc["arguments"],
            })

        if parsed["tool_calls"]:
            stop_reason = "tool_use"
        elif max_tokens and out_tok >= int(max_tokens):
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        return False, {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
        }


class _APIRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _log_req(self, status_code):
        if getattr(self.server, "verbose", False):
            print(f"[api] {self.command} {self.path} -> {status_code}", flush=True)

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, x-stainless-os, x-stainless-lang, x-stainless-package-version, x-stainless-runtime, x-stainless-runtime-version, x-stainless-arch, x-stainless-retry-count")

    def _send_json(self, status_code, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self._send_cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)
        self._log_req(status_code)

    def _send_error_json(self, status_code, message, err_type="invalid_request_error", anthropic_fmt=False):
        if anthropic_fmt:
            payload = {"type": "error", "error": {"type": err_type, "message": message}}
        else:
            payload = {"error": {"message": message, "type": err_type, "param": None, "code": None}}
        self._send_json(status_code, payload)

    def _write_sse_bytes(self, data_bytes):
        try:
            self.wfile.write(data_bytes)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _send_sse_openai_chat(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._send_cors()
        self.end_headers()
        self._log_req(200)
        try:
            for ev in events:
                if ev == "__keepalive__":
                    if not self._write_sse_bytes(b": keepalive\n\n"):
                        return
                    continue
                line = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                if not self._write_sse_bytes(line):
                    return
            self._write_sse_bytes(b"data: [DONE]\n\n")
        except Exception as e:
            if getattr(self.server, "verbose", False):
                traceback.print_exc()
                print(f"[api] stream error: {e}", flush=True)
        finally:
            self.close_connection = True

    def _send_sse_named(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._send_cors()
        self.end_headers()
        self._log_req(200)
        try:
            for ev_name, data in events:
                if ev_name == "__keepalive__":
                    if not self._write_sse_bytes(b": keepalive\n\n"):
                        return
                    continue
                chunk = f"event: {ev_name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
                if not self._write_sse_bytes(chunk):
                    return
        except Exception as e:
            if getattr(self.server, "verbose", False):
                traceback.print_exc()
                print(f"[api] stream error: {e}", flush=True)
        finally:
            self.close_connection = True

    def _check_auth(self, anthropic_fmt=False):
        expected = self.server.service.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        x_key = self.headers.get("x-api-key", "")
        token = auth[7:].strip() if auth.startswith("Bearer ") else auth.strip()
        if token == expected or x_key == expected:
            return True
        self._send_error_json(401, "invalid api key", err_type="authentication_error", anthropic_fmt=anthropic_fmt)
        return False

    def _read_chunked(self):
        chunks = []
        while True:
            size_line = self.rfile.readline(65536)
            if not size_line:
                break
            size_str = size_line.split(b";", 1)[0].strip()
            if not size_str:
                continue
            chunk_size = int(size_str, 16)
            if chunk_size == 0:
                while True:
                    trailer = self.rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            data = self.rfile.read(chunk_size)
            chunks.append(data)
            self.rfile.readline(4)
        return b"".join(chunks)

    def _read_json(self, anthropic_fmt=False):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            raw = self._read_chunked()
        else:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
        ce = (self.headers.get("Content-Encoding") or "").lower()
        if "gzip" in ce:
            try:
                raw = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
            except Exception as e:
                self._send_error_json(400, f"invalid gzip body: {e}", anthropic_fmt=anthropic_fmt)
                return None
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_error_json(400, f"invalid JSON body: {e}", anthropic_fmt=anthropic_fmt)
            return None
        if not isinstance(body, dict):
            self._send_error_json(400, "JSON body must be an object", anthropic_fmt=anthropic_fmt)
            return None
        return body

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._send_cors()
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urlparse(self.path).path.rstrip("/")
        if path in ("", "/health", "/v1", "/api/hello"):
            self._send_json(200, {"status": "ok", "model": self.server.service.model_id, "apis": ["chat_completions", "responses", "anthropic_messages"]})
            return
        if not self._check_auth(anthropic_fmt=False):
            return
        if path in ("/v1/models", "/models"):
            self._send_json(200, self.server.service.handle_models_list())
            return
        if path.startswith("/v1/models/") or path.startswith("/models/"):
            mid = path.split("/")[-1]
            info = self.server.service.handle_model_retrieve(mid)
            if info is None:
                self._send_error_json(404, f"model not found: {mid}", err_type="not_found_error")
            else:
                self._send_json(200, info)
            return
        if path.startswith("/v1/responses/") or path.startswith("/responses/"):
            rid = path.split("/")[-1]
            info = self.server.service.handle_get_response(rid)
            if info is None:
                self._send_error_json(404, f"response not found: {rid}", err_type="not_found_error")
            else:
                self._send_json(200, info)
            return
        self._send_error_json(404, f"unknown endpoint: {path}", err_type="not_found_error")

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/")
        is_anthropic = path in ("/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens")
        if not self._check_auth(anthropic_fmt=is_anthropic):
            return
        body = self._read_json(anthropic_fmt=is_anthropic)
        if body is None:
            return
        try:
            if path in ("/v1/chat/completions", "/chat/completions"):
                is_stream, res = self.server.service.handle_chat_completions(body)
                if is_stream:
                    self._send_sse_openai_chat(res)
                else:
                    self._send_json(200, res)
                return

            if path in ("/v1/responses", "/responses"):
                is_stream, res = self.server.service.handle_responses(body)
                if is_stream:
                    self._send_sse_named(res)
                else:
                    self._send_json(200, res)
                return

            if path in ("/v1/messages", "/messages"):
                is_stream, res = self.server.service.handle_anthropic_messages(body)
                if is_stream:
                    self._send_sse_named(res)
                else:
                    self._send_json(200, res)
                return

            if path in ("/v1/messages/count_tokens", "/messages/count_tokens"):
                self._send_json(200, self.server.service.handle_anthropic_count_tokens(body))
                return

            self._send_error_json(404, f"unknown endpoint: {path}", err_type="not_found_error", anthropic_fmt=is_anthropic)
        except Exception as e:
            traceback.print_exc()
            self._send_error_json(500, f"internal server error: {e}", err_type="api_error", anthropic_fmt=is_anthropic)


class ModelAPIServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host, port, service, verbose=False):
        self.service = service
        self.verbose = verbose
        super().__init__((host, port), _APIRequestHandler)

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)):
            return
        super().handle_error(request, client_address)


class _IPv6ModelAPIServer(ModelAPIServer):
    address_family = socket.AF_INET6


def create_api_server(backend, host="127.0.0.1", port=8000, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None, verbose=False):
    bind_host = "127.0.0.1" if host == "localhost" else host
    return ModelAPIServer(bind_host, port, ModelAPIService(backend, model_id=model_id, api_key=api_key), verbose=verbose)


def serve_api(backend, host="127.0.0.1", port=8000, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None, verbose=True):
    server = create_api_server(backend, host=host, port=port, model_id=model_id, api_key=api_key, verbose=verbose)
    bound_host, bound_port = server.server_address[:2]
    v6_server = None
    if host in ("127.0.0.1", "localhost"):
        try:
            v6_server = _IPv6ModelAPIServer("::1", bound_port, server.service, verbose=verbose)
            t6 = threading.Thread(target=v6_server.serve_forever, daemon=True)
            t6.start()
            print(f"Serving 3-way API (Chat Completions, Responses, Anthropic Messages) on http://{bound_host}:{bound_port} and http://[::1]:{bound_port}", flush=True)
        except Exception:
            v6_server = None
            print(f"Serving 3-way API (Chat Completions, Responses, Anthropic Messages) on http://{bound_host}:{bound_port}", flush=True)
    else:
        print(f"Serving 3-way API (Chat Completions, Responses, Anthropic Messages) on http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if v6_server is not None:
            v6_server.shutdown()
            v6_server.server_close()
        server.server_close()


def main():
    parser = argparse.ArgumentParser(prog="gptmodel-serve")
    parser.add_argument("--checkpoint", default="checkpoints/qwen2.5_coder_gold25k_best.pt")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--model-id", default="qwen2.5-coder-1.5b-gold25k")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    backend = ModelEngine(
        args.checkpoint,
        tokenizer_path=args.tokenizer,
        max_new_tokens=args.max_new_tokens,
        context_length=args.context_length,
        temperature=args.temperature,
    )
    serve_api(
        backend,
        host=args.host,
        port=args.port,
        model_id=args.model_id,
        api_key=args.api_key,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
