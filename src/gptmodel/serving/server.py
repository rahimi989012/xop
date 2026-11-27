import argparse
import asyncio
import gc
import inspect
import json
import queue
import socket
import threading
import time
import uuid
import zlib

import anthropic.types as ant
import openai.types as ot
import openai.types.chat as oc
import openai.types.responses as orsp
import uvicorn
from anthropic.types.raw_message_delta_event import Delta as AntDelta
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai.types.chat.chat_completion import Choice as OaiChatChoice
from openai.types.chat.chat_completion_chunk import (
    Choice as OaiChunkChoice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function as OaiFunction,
)
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails
from sse_starlette.sse import EventSourceResponse, ServerSentEvent

from .engine import ModelEngine
from .protocols import (
    anthropic_to_internal,
    first_tool_open_pos,
    normalize_tool_specs,
    openai_chat_to_internal,
    parse_model_output,
    responses_to_internal,
    split_streaming_tool_prefix,
    strip_tool_tags,
    tools_enabled,
    trailing_tag_prefix_len,
)


_STREAM_END = object()


def _new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _response_dict_with_text(resp_obj, output_text):
    d = resp_obj.model_dump(mode="json")
    d["output_text"] = output_text
    return d


def _visible_fallback(raw, parsed):
    if parsed.get("text"):
        return parsed["text"]
    if parsed.get("thinking"):
        return parsed["thinking"]
    tpos = first_tool_open_pos(raw)
    if tpos >= 0:
        cleaned = strip_tool_tags(raw[:tpos]).strip()
        return cleaned or "Done."
    cleaned = strip_tool_tags(raw).strip()
    if cleaned.startswith("{") and '"name"' in cleaned:
        return "Done."
    return cleaned or raw.strip() or "Done."


def _make_chat_chunk(cmpl_id, created, model_name, delta, finish_reason=None, usage=None):
    return oc.ChatCompletionChunk(
        id=cmpl_id,
        object="chat.completion.chunk",
        created=created,
        model=model_name,
        choices=[OaiChunkChoice(index=0, delta=delta, finish_reason=finish_reason)],
        usage=usage,
    ).model_dump(mode="json", exclude_none=True)


def _dump_ant(obj):
    d = obj.model_dump(mode="json", exclude_none=True)
    t = d.get("type")
    if t == "message":
        d.setdefault("stop_reason", None)
        d.setdefault("stop_sequence", None)
    elif t == "message_start" and isinstance(d.get("message"), dict):
        d["message"].setdefault("stop_reason", None)
        d["message"].setdefault("stop_sequence", None)
    elif t == "message_delta" and isinstance(d.get("delta"), dict):
        d["delta"].setdefault("stop_reason", None)
        d["delta"].setdefault("stop_sequence", None)
    return d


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
                yield _make_chat_chunk(cmpl_id, created, model_name, ChoiceDelta(role="assistant", content=""))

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
                            action, split_at = split_streaming_tool_prefix(buf, has_tools=has_tools)
                            if action == "tool":
                                tool_mode = True
                                before = buf[:split_at]
                                if before and before.strip():
                                    streamed_any = True
                                    yield _make_chat_chunk(cmpl_id, created, model_name, ChoiceDelta(content=before))
                                buf = ""
                                continue
                            if not streamed_any and buf.strip() == "" and len(buf) < 16:
                                continue
                            json_hold = action == "hold_from"
                            emit = buf[:split_at]
                            buf = buf[split_at:]
                            if emit:
                                streamed_any = True
                                yield _make_chat_chunk(cmpl_id, created, model_name, ChoiceDelta(content=emit))
                        elif kind == "error":
                            raise val
                        elif kind == "done":
                            raw, in_tok, out_tok = val
                            break

                    parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
                    if parsed["tool_calls"]:
                        for idx, tc in enumerate(parsed["tool_calls"]):
                            call_id = _new_id("call")
                            yield _make_chat_chunk(
                                cmpl_id,
                                created,
                                model_name,
                                ChoiceDelta(tool_calls=[ChoiceDeltaToolCall(index=idx, id=call_id, type="function", function=ChoiceDeltaToolCallFunction(name=tc["name"], arguments=""))]),
                            )
                            yield _make_chat_chunk(
                                cmpl_id,
                                created,
                                model_name,
                                ChoiceDelta(tool_calls=[ChoiceDeltaToolCall(index=idx, function=ChoiceDeltaToolCallFunction(arguments=json.dumps(tc["arguments"])))]),
                            )
                        finish_reason = "tool_calls"
                    else:
                        if buf and not tool_mode and not json_hold:
                            rem = strip_tool_tags(buf)
                            if rem:
                                streamed_any = True
                                yield _make_chat_chunk(cmpl_id, created, model_name, ChoiceDelta(content=rem))
                        elif not streamed_any:
                            fallback = _visible_fallback(raw, parsed)
                            yield _make_chat_chunk(cmpl_id, created, model_name, ChoiceDelta(content=fallback))
                        finish_reason = "stop"

                    usage_obj = (
                        ot.CompletionUsage(prompt_tokens=in_tok, completion_tokens=out_tok, total_tokens=in_tok + out_tok)
                        if include_usage
                        else None
                    )
                    yield _make_chat_chunk(cmpl_id, created, model_name, ChoiceDelta(), finish_reason=finish_reason, usage=usage_obj)
                finally:
                    cancel_ev.set()

            return True, _iter_events()

        raw, in_tok, out_tok = self._run_chat(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop, tool_specs=allowed_specs
        )
        parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
        if parsed["tool_calls"]:
            tool_calls = [
                ChatCompletionMessageFunctionToolCall(
                    id=_new_id("call"),
                    type="function",
                    function=OaiFunction(name=tc["name"], arguments=json.dumps(tc["arguments"])),
                )
                for tc in parsed["tool_calls"]
            ]
            msg = oc.ChatCompletionMessage(role="assistant", content=parsed["text"] or None, tool_calls=tool_calls)
            finish_reason = "tool_calls"
        else:
            text_out = _visible_fallback(raw, parsed)
            msg = oc.ChatCompletionMessage(role="assistant", content=text_out)
            finish_reason = "length" if (max_tokens and out_tok >= int(max_tokens)) else "stop"

        comp = oc.ChatCompletion(
            id=cmpl_id,
            object="chat.completion",
            created=created,
            model=model_name,
            choices=[OaiChatChoice(index=0, message=msg, finish_reason=finish_reason)],
            usage=ot.CompletionUsage(prompt_tokens=in_tok, completion_tokens=out_tok, total_tokens=in_tok + out_tok),
        )
        d = comp.model_dump(mode="json")
        if parsed.get("thinking"):
            d["choices"][0]["message"]["reasoning_content"] = parsed["thinking"]
        return False, d

    def _build_response_obj(self, resp_id, created_at, body, prev_id, model_name, max_tokens, temperature, top_p, raw, in_tok, out_tok, has_tools, allowed_specs):
        parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
        output_items = []
        output_text = ""

        if parsed["tool_calls"]:
            for tc in parsed["tool_calls"]:
                output_items.append(orsp.ResponseFunctionToolCall(
                    id=_new_id("fc"),
                    type="function_call",
                    status="completed",
                    call_id=_new_id("call"),
                    name=tc["name"],
                    arguments=json.dumps(tc["arguments"]),
                ))
        else:
            output_text = _visible_fallback(raw, parsed)
            output_items.append(orsp.ResponseOutputMessage(
                id=_new_id("msg"),
                type="message",
                status="completed",
                role="assistant",
                content=[orsp.ResponseOutputText(type="output_text", text=output_text, annotations=[])],
            ))

        usage = orsp.ResponseUsage(
            input_tokens=in_tok,
            input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
            output_tokens=out_tok,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=in_tok + out_tok,
        )
        resp_obj = orsp.Response(
            id=resp_id,
            object="response",
            created_at=float(created_at),
            status="completed",
            error=None,
            incomplete_details=None,
            instructions=body.get("instructions") if isinstance(body.get("instructions"), str) else None,
            max_output_tokens=max_tokens,
            model=model_name,
            output=output_items,
            parallel_tool_calls=True,
            previous_response_id=prev_id,
            temperature=temperature if temperature is not None else 1.0,
            tool_choice=body.get("tool_choice") or "auto",
            tools=[],
            top_p=top_p if top_p is not None else 1.0,
            usage=usage,
        )
        return resp_obj, output_text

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
            resp_obj, output_text = self._build_response_obj(
                resp_id, created_at, body, prev_id, model_name, max_tokens, temperature, top_p, raw, in_tok, out_tok, has_tools, allowed_specs
            )
            payload = _response_dict_with_text(resp_obj, output_text)
            self._save_response(resp_id, payload, messages + [{"role": "assistant", "content": raw}])
            return False, payload

        def _iter_events():
            seq = 0

            def _next_seq():
                nonlocal seq
                cur = seq
                seq += 1
                return cur

            base_resp = orsp.Response(
                id=resp_id,
                object="response",
                created_at=float(created_at),
                status="in_progress",
                error=None,
                incomplete_details=None,
                instructions=body.get("instructions") if isinstance(body.get("instructions"), str) else None,
                max_output_tokens=max_tokens,
                model=model_name,
                output=[],
                parallel_tool_calls=True,
                previous_response_id=prev_id,
                temperature=temperature if temperature is not None else 1.0,
                tool_choice=body.get("tool_choice") or "auto",
                tools=[],
                top_p=top_p if top_p is not None else 1.0,
            )
            ev_c = orsp.ResponseCreatedEvent(type="response.created", response=base_resp, sequence_number=_next_seq())
            yield ("response.created", _response_dict_with_text_event(ev_c, ""))
            ev_p = orsp.ResponseInProgressEvent(type="response.in_progress", response=base_resp, sequence_number=_next_seq())
            yield ("response.in_progress", _response_dict_with_text_event(ev_p, ""))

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
                init_msg = orsp.ResponseOutputMessage(id=msg_item_id, type="message", status="in_progress", role="assistant", content=[])
                part = orsp.ResponseOutputText(type="output_text", text="", annotations=[])
                ev1 = orsp.ResponseOutputItemAddedEvent(type="response.output_item.added", output_index=0, item=init_msg, sequence_number=_next_seq())
                ev2 = orsp.ResponseContentPartAddedEvent(type="response.content_part.added", item_id=msg_item_id, output_index=0, content_index=0, part=part, sequence_number=_next_seq())
                return [
                    ("response.output_item.added", ev1.model_dump(mode="json")),
                    ("response.content_part.added", ev2.model_dump(mode="json")),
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
                        action, split_at = split_streaming_tool_prefix(buf, has_tools=has_tools)
                        if action == "tool":
                            tool_mode = True
                            before = buf[:split_at]
                            if before and before.strip():
                                for ev in _open_msg():
                                    yield ev
                                emitted_parts.append(before)
                                ev_d = orsp.ResponseTextDeltaEvent(type="response.output_text.delta", item_id=msg_item_id, output_index=0, content_index=0, delta=before, logprobs=[], sequence_number=_next_seq())
                                yield ("response.output_text.delta", ev_d.model_dump(mode="json"))
                            buf = ""
                            continue
                        if not msg_opened and buf.strip() == "" and len(buf) < 16:
                            continue
                        json_hold = action == "hold_from"
                        emit = buf[:split_at]
                        buf = buf[split_at:]
                        if emit:
                            for ev in _open_msg():
                                yield ev
                            emitted_parts.append(emit)
                            ev_d = orsp.ResponseTextDeltaEvent(type="response.output_text.delta", item_id=msg_item_id, output_index=0, content_index=0, delta=emit, logprobs=[], sequence_number=_next_seq())
                            yield ("response.output_text.delta", ev_d.model_dump(mode="json"))
                    elif kind == "error":
                        raise val
                    elif kind == "done":
                        raw, in_tok, out_tok = val
                        break

                resp_obj, output_text = self._build_response_obj(
                    resp_id, created_at, body, prev_id, model_name, max_tokens, temperature, top_p, raw, in_tok, out_tok, has_tools, allowed_specs
                )
                payload = _response_dict_with_text(resp_obj, output_text)
                self._save_response(resp_id, payload, messages + [{"role": "assistant", "content": raw}])

                out_idx = 0
                has_fc = any(it.type == "function_call" for it in resp_obj.output)
                if msg_opened or not has_fc:
                    if not msg_opened and not has_fc:
                        for ev in _open_msg():
                            yield ev
                    if buf and not tool_mode and not json_hold:
                        rem = strip_tool_tags(buf)
                        if rem:
                            emitted_parts.append(rem)
                            ev_d = orsp.ResponseTextDeltaEvent(type="response.output_text.delta", item_id=msg_item_id, output_index=0, content_index=0, delta=rem, logprobs=[], sequence_number=_next_seq())
                            yield ("response.output_text.delta", ev_d.model_dump(mode="json"))
                    final_txt = "".join(emitted_parts) or output_text
                    if not emitted_parts and final_txt and not has_fc:
                        ev_d = orsp.ResponseTextDeltaEvent(type="response.output_text.delta", item_id=msg_item_id, output_index=0, content_index=0, delta=final_txt, logprobs=[], sequence_number=_next_seq())
                        yield ("response.output_text.delta", ev_d.model_dump(mode="json"))
                    if msg_opened:
                        part_done = orsp.ResponseOutputText(type="output_text", text=final_txt, annotations=[])
                        item_done = orsp.ResponseOutputMessage(id=msg_item_id, type="message", status="completed", role="assistant", content=[part_done])
                        yield ("response.output_text.done", orsp.ResponseTextDoneEvent(type="response.output_text.done", item_id=msg_item_id, output_index=0, content_index=0, text=final_txt, logprobs=[], sequence_number=_next_seq()).model_dump(mode="json"))
                        yield ("response.content_part.done", orsp.ResponseContentPartDoneEvent(type="response.content_part.done", item_id=msg_item_id, output_index=0, content_index=0, part=part_done, sequence_number=_next_seq()).model_dump(mode="json"))
                        yield ("response.output_item.done", orsp.ResponseOutputItemDoneEvent(type="response.output_item.done", output_index=0, item=item_done, sequence_number=_next_seq()).model_dump(mode="json"))
                        out_idx = 1

                for item in resp_obj.output:
                    if item.type == "function_call":
                        init_fc = orsp.ResponseFunctionToolCall(id=item.id, type="function_call", status="in_progress", call_id=item.call_id, name=item.name, arguments="")
                        yield ("response.output_item.added", orsp.ResponseOutputItemAddedEvent(type="response.output_item.added", output_index=out_idx, item=init_fc, sequence_number=_next_seq()).model_dump(mode="json"))
                        yield ("response.function_call_arguments.delta", orsp.ResponseFunctionCallArgumentsDeltaEvent(type="response.function_call_arguments.delta", item_id=item.id, output_index=out_idx, delta=item.arguments, sequence_number=_next_seq()).model_dump(mode="json"))
                        yield ("response.function_call_arguments.done", orsp.ResponseFunctionCallArgumentsDoneEvent(type="response.function_call_arguments.done", item_id=item.id, output_index=out_idx, arguments=item.arguments, name=item.name, sequence_number=_next_seq()).model_dump(mode="json"))
                        yield ("response.output_item.done", orsp.ResponseOutputItemDoneEvent(type="response.output_item.done", output_index=out_idx, item=item, sequence_number=_next_seq()).model_dump(mode="json"))
                        out_idx += 1

                ev_done = orsp.ResponseCompletedEvent(type="response.completed", response=resp_obj, sequence_number=_next_seq())
                yield ("response.completed", _response_dict_with_text_event(ev_done, output_text))
            finally:
                cancel_ev.set()

        return True, _iter_events()

    def handle_get_response(self, resp_id):
        return self.responses_store.get(resp_id)

    def handle_anthropic_count_tokens(self, body):
        messages = anthropic_to_internal(body)
        n = self.backend.count_tokens(messages)
        return ant.MessageTokensCount(input_tokens=n).model_dump(mode="json", exclude_none=True)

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
                start_msg = ant.Message(
                    id=msg_id,
                    type="message",
                    role="assistant",
                    model=model_name,
                    content=[],
                    stop_reason=None,
                    stop_sequence=None,
                    usage=ant.Usage(input_tokens=in_tok, output_tokens=0),
                )
                yield ("message_start", _dump_ant(ant.RawMessageStartEvent(type="message_start", message=start_msg)))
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
                        evs.extend(_close_block())
                    open_block_type = btype
                    if btype == "thinking":
                        blk = ant.ThinkingBlock(type="thinking", thinking="", signature="")
                    else:
                        emitted_text = True
                        blk = ant.TextBlock(type="text", text="")
                    evs.append(("content_block_start", _dump_ant(ant.RawContentBlockStartEvent(type="content_block_start", index=block_idx, content_block=blk))))
                    return evs

                def _close_block():
                    nonlocal open_block_type
                    if open_block_type is None:
                        return []
                    evs = []
                    if open_block_type == "thinking":
                        evs.append(("content_block_delta", _dump_ant(ant.RawContentBlockDeltaEvent(type="content_block_delta", index=block_idx, delta=ant.SignatureDelta(type="signature_delta", signature="")))))
                    evs.append(("content_block_stop", _dump_ant(ant.RawContentBlockStopEvent(type="content_block_stop", index=block_idx))))
                    open_block_type = None
                    _advance_idx()
                    return evs

                def _emit_delta(delta_obj):
                    return ("content_block_delta", _dump_ant(ant.RawContentBlockDeltaEvent(type="content_block_delta", index=block_idx, delta=delta_obj)))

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
                                            yield _emit_delta(ant.TextDelta(type="text_delta", text=pre))
                                            for ev in _close_block():
                                                yield ev
                                        mode = "thinking"
                                        buf = rest.lstrip("\n")
                                        continue
                                    action, split_at = split_streaming_tool_prefix(buf, has_tools=has_tools)
                                    if action == "tool":
                                        pre = buf[:split_at]
                                        if pre.strip():
                                            for ev in _ensure_block("text"):
                                                yield ev
                                            yield _emit_delta(ant.TextDelta(type="text_delta", text=pre))
                                            for ev in _close_block():
                                                yield ev
                                        mode = "tool"
                                        buf = ""
                                        break
                                    if buf.strip() == "" and len(buf) < 16:
                                        break
                                    json_hold = action == "hold_from"
                                    if split_at <= 0:
                                        break
                                    emit = buf[:split_at]
                                    buf = buf[split_at:]
                                    mode = "text"
                                    for ev in _ensure_block("text"):
                                        yield ev
                                    yield _emit_delta(ant.TextDelta(type="text_delta", text=emit))
                                elif mode == "thinking":
                                    t_end_tag = "</|think|>" if "</|think|>" in buf else ("</think>" if "</think>" in buf else None)
                                    if t_end_tag is not None:
                                        pre, rest = buf.split(t_end_tag, 1)
                                        if pre:
                                            for ev in _ensure_block("thinking"):
                                                yield ev
                                            yield _emit_delta(ant.ThinkingDelta(type="thinking_delta", thinking=pre.rstrip("\n")))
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
                                    yield _emit_delta(ant.ThinkingDelta(type="thinking_delta", thinking=emit))
                                elif mode == "text":
                                    action, split_at = split_streaming_tool_prefix(buf, has_tools=has_tools)
                                    if action == "tool":
                                        pre = buf[:split_at]
                                        if pre:
                                            for ev in _ensure_block("text"):
                                                yield ev
                                            yield _emit_delta(ant.TextDelta(type="text_delta", text=pre))
                                        for ev in _close_block():
                                            yield ev
                                        mode = "tool"
                                        buf = ""
                                        break
                                    json_hold = action == "hold_from"
                                    if split_at <= 0:
                                        break
                                    emit = buf[:split_at]
                                    buf = buf[split_at:]
                                    for ev in _ensure_block("text"):
                                        yield ev
                                    yield _emit_delta(ant.TextDelta(type="text_delta", text=emit))
                        elif kind == "error":
                            raise val
                        elif kind == "done":
                            raw, in_tok, out_tok = val
                            break

                    parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
                    if buf and mode != "tool" and not json_hold and not parsed["tool_calls"]:
                        rem = strip_tool_tags(buf)
                        if rem:
                            btype = "thinking" if mode == "thinking" else "text"
                            for ev in _ensure_block(btype):
                                yield ev
                            if btype == "thinking":
                                yield _emit_delta(ant.ThinkingDelta(type="thinking_delta", thinking=rem))
                            else:
                                yield _emit_delta(ant.TextDelta(type="text_delta", text=rem))
                    for ev in _close_block():
                        yield ev

                    if not emitted_text and not parsed["tool_calls"]:
                        fallback = _visible_fallback(raw, parsed)
                        for ev in _ensure_block("text"):
                            yield ev
                        yield _emit_delta(ant.TextDelta(type="text_delta", text=fallback))
                        for ev in _close_block():
                            yield ev

                    for tc in parsed["tool_calls"]:
                        tid = _new_id("toolu")
                        tu_blk = ant.ToolUseBlock(type="tool_use", id=tid, name=tc["name"], input={})
                        yield ("content_block_start", _dump_ant(ant.RawContentBlockStartEvent(type="content_block_start", index=block_idx, content_block=tu_blk)))
                        yield _emit_delta(ant.InputJSONDelta(type="input_json_delta", partial_json=json.dumps(tc["arguments"])))
                        yield ("content_block_stop", _dump_ant(ant.RawContentBlockStopEvent(type="content_block_stop", index=block_idx)))
                        _advance_idx()

                    if parsed["tool_calls"]:
                        stop_reason = "tool_use"
                    elif max_tokens and out_tok >= int(max_tokens):
                        stop_reason = "max_tokens"
                    else:
                        stop_reason = "end_turn"

                    yield ("message_delta", _dump_ant(ant.RawMessageDeltaEvent(type="message_delta", delta=AntDelta(stop_reason=stop_reason, stop_sequence=None), usage=ant.MessageDeltaUsage(output_tokens=out_tok))))
                    yield ("message_stop", _dump_ant(ant.RawMessageStopEvent(type="message_stop")))
                finally:
                    cancel_ev.set()

            return True, _iter_events()

        raw, in_tok, out_tok = self._run_chat(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop_seqs, tool_specs=allowed_specs
        )
        parsed = parse_model_output(raw, has_tools=has_tools, allowed_specs=allowed_specs)
        content_blocks = []
        if parsed["thinking"]:
            content_blocks.append(ant.ThinkingBlock(type="thinking", thinking=parsed["thinking"], signature=""))
        if parsed["text"]:
            content_blocks.append(ant.TextBlock(type="text", text=parsed["text"]))
        elif not parsed["tool_calls"]:
            content_blocks.append(ant.TextBlock(type="text", text=_visible_fallback(raw, parsed)))
        for tc in parsed["tool_calls"]:
            content_blocks.append(ant.ToolUseBlock(
                type="tool_use",
                id=_new_id("toolu"),
                name=tc["name"],
                input=tc["arguments"],
            ))

        if parsed["tool_calls"]:
            stop_reason = "tool_use"
        elif max_tokens and out_tok >= int(max_tokens):
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        msg_obj = ant.Message(
            id=msg_id,
            type="message",
            role="assistant",
            model=model_name,
            content=content_blocks,
            stop_reason=stop_reason,
            stop_sequence=None,
            usage=ant.Usage(input_tokens=in_tok, output_tokens=out_tok),
        )
        return False, _dump_ant(msg_obj)


def _response_dict_with_text_event(ev_obj, output_text):
    d = ev_obj.model_dump(mode="json")
    if isinstance(d.get("response"), dict):
        d["response"]["output_text"] = output_text
    return d


def _error_response(status_code, message, err_type="invalid_request_error", anthropic_fmt=False):
    if anthropic_fmt:
        payload = {"type": "error", "error": {"type": err_type, "message": message}}
    else:
        payload = {"error": {"message": message, "type": err_type, "param": None, "code": None}}
    return JSONResponse(status_code=status_code, content=payload)


def _check_auth(request: Request, service: ModelAPIService, anthropic_fmt=False):
    expected = service.api_key
    if not expected:
        return None
    auth = request.headers.get("authorization", "")
    x_key = request.headers.get("x-api-key", "")
    token = auth[7:].strip() if auth.startswith("Bearer ") else auth.strip()
    if token == expected or x_key == expected:
        return None
    return _error_response(401, "invalid api key", err_type="authentication_error", anthropic_fmt=anthropic_fmt)


async def _parse_json_body(request: Request, anthropic_fmt=False):
    raw = await request.body()
    if not raw:
        return {}
    if "gzip" in (request.headers.get("content-encoding") or "").lower():
        try:
            raw = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
        except Exception as e:
            return _error_response(400, f"invalid gzip body: {e}", anthropic_fmt=anthropic_fmt)
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception as e:
        return _error_response(400, f"invalid JSON body: {e}", anthropic_fmt=anthropic_fmt)
    if not isinstance(body, dict):
        return _error_response(400, "JSON body must be an object", anthropic_fmt=anthropic_fmt)
    return body


def create_app(service: ModelAPIService, api_mode="all"):
    title = "gptmodel OpenAI Engine" if api_mode == "openai" else "gptmodel 3-way API"
    app = FastAPI(title=title, version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _always_cors(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Access-Control-Allow-Origin", "*")
        response.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
        response.headers.setdefault("Access-Control-Allow-Headers", "*")
        return response

    @app.options("/{full_path:path}")
    async def preflight_options():
        return Response(
            status_code=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            },
        )

    @app.api_route("/", methods=["GET", "HEAD"])
    @app.api_route("/health", methods=["GET", "HEAD"])
    @app.api_route("/v1", methods=["GET", "HEAD"])
    @app.api_route("/api/hello", methods=["GET", "HEAD"])
    async def health():
        apis = ["chat_completions", "responses"] if api_mode == "openai" else ["chat_completions", "responses", "anthropic_messages"]
        return {
            "status": "ok",
            "model": service.model_id,
            "apis": apis,
        }

    @app.get("/v1/models")
    @app.get("/models")
    async def list_models(request: Request):
        err = _check_auth(request, service, anthropic_fmt=False)
        if err is not None:
            return err
        return service.handle_models_list()

    @app.get("/v1/models/{model_id}")
    @app.get("/models/{model_id}")
    async def get_model(model_id: str, request: Request):
        err = _check_auth(request, service, anthropic_fmt=False)
        if err is not None:
            return err
        info = service.handle_model_retrieve(model_id)
        if info is None:
            return _error_response(404, f"model not found: {model_id}", err_type="not_found_error")
        return info

    @app.get("/v1/responses/{resp_id}")
    @app.get("/responses/{resp_id}")
    async def get_response(resp_id: str, request: Request):
        err = _check_auth(request, service, anthropic_fmt=False)
        if err is not None:
            return err
        info = service.handle_get_response(resp_id)
        if info is None:
            return _error_response(404, f"response not found: {resp_id}", err_type="not_found_error")
        return info

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def chat_completions(request: Request):
        err = _check_auth(request, service, anthropic_fmt=False)
        if err is not None:
            return err
        body = await _parse_json_body(request, anthropic_fmt=False)
        if isinstance(body, JSONResponse):
            return body
        try:
            is_stream, res = service.handle_chat_completions(body)
        except Exception as e:
            return _error_response(500, f"internal server error: {e}", err_type="api_error", anthropic_fmt=False)
        if not is_stream:
            return res

        async def _sse_gen():
            it = iter(res)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    ev = await asyncio.to_thread(next, it, _STREAM_END)
                    if ev is _STREAM_END:
                        yield ServerSentEvent(data="[DONE]")
                        break
                    if ev == "__keepalive__":
                        yield ServerSentEvent(comment="keepalive")
                    else:
                        yield ServerSentEvent(data=json.dumps(ev))
            finally:
                if hasattr(res, "close"):
                    res.close()

        return EventSourceResponse(_sse_gen(), sep="\n")

    @app.post("/v1/responses")
    @app.post("/responses")
    async def responses_create(request: Request):
        err = _check_auth(request, service, anthropic_fmt=False)
        if err is not None:
            return err
        body = await _parse_json_body(request, anthropic_fmt=False)
        if isinstance(body, JSONResponse):
            return body
        try:
            is_stream, res = service.handle_responses(body)
        except Exception as e:
            return _error_response(500, f"internal server error: {e}", err_type="api_error", anthropic_fmt=False)
        if not is_stream:
            return res

        async def _sse_gen():
            it = iter(res)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    item = await asyncio.to_thread(next, it, _STREAM_END)
                    if item is _STREAM_END:
                        break
                    ev_name, data = item
                    if ev_name == "__keepalive__":
                        yield ServerSentEvent(comment="keepalive")
                    else:
                        yield ServerSentEvent(event=ev_name, data=json.dumps(data))
            finally:
                if hasattr(res, "close"):
                    res.close()

        return EventSourceResponse(_sse_gen(), sep="\n")

    if api_mode != "openai":
        @app.post("/v1/messages")
        @app.post("/messages")
        async def anthropic_messages(request: Request):
            err = _check_auth(request, service, anthropic_fmt=True)
            if err is not None:
                return err
            body = await _parse_json_body(request, anthropic_fmt=True)
            if isinstance(body, JSONResponse):
                return body
            try:
                is_stream, res = service.handle_anthropic_messages(body)
            except Exception as e:
                return _error_response(500, f"internal server error: {e}", err_type="api_error", anthropic_fmt=True)
            if not is_stream:
                return res

            async def _sse_gen():
                it = iter(res)
                try:
                    while True:
                        if await request.is_disconnected():
                            break
                        item = await asyncio.to_thread(next, it, _STREAM_END)
                        if item is _STREAM_END:
                            break
                        ev_name, data = item
                        yield ServerSentEvent(event=ev_name, data=json.dumps(data))
                finally:
                    if hasattr(res, "close"):
                        res.close()

            return EventSourceResponse(_sse_gen(), sep="\n")

        @app.post("/v1/messages/count_tokens")
        @app.post("/messages/count_tokens")
        async def anthropic_count_tokens(request: Request):
            err = _check_auth(request, service, anthropic_fmt=True)
            if err is not None:
                return err
            body = await _parse_json_body(request, anthropic_fmt=True)
            if isinstance(body, JSONResponse):
                return body
            return service.handle_anthropic_count_tokens(body)

    return app


def _bind_tcp_socket(family, host, port):
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(2048)
    sock.setblocking(False)
    return sock


class ModelAPIServer:
    def __init__(self, host, port, service, verbose=False, dual_stack=False, api_mode="all"):
        self.service = service
        self.verbose = verbose
        self.api_mode = api_mode
        self.app = create_app(service, api_mode=api_mode)
        bind_host = "127.0.0.1" if host == "localhost" else host
        family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
        sock = _bind_tcp_socket(family, bind_host, port)
        self.sockets = [sock]
        self.server_address = sock.getsockname()[:2]
        if dual_stack and host in ("127.0.0.1", "localhost"):
            try:
                sock_v6 = _bind_tcp_socket(socket.AF_INET6, "::1", self.server_address[1])
                self.sockets.append(sock_v6)
            except Exception:
                pass
        config = uvicorn.Config(
            self.app,
            host=bind_host,
            port=self.server_address[1],
            log_level="info" if verbose else "warning",
            access_log=verbose,
            timeout_graceful_shutdown=1,
        )
        self._uvicorn = uvicorn.Server(config)
        self._done = threading.Event()

    def serve_forever(self):
        self._done.clear()
        try:
            self._uvicorn.run(sockets=self.sockets)
        finally:
            self._done.set()

    def shutdown(self):
        self._uvicorn.should_exit = True
        self._done.wait(timeout=3.0)

    def server_close(self):
        self._uvicorn.should_exit = True
        self._done.wait(timeout=3.0)
        for s in self.sockets:
            try:
                s.close()
            except Exception:
                pass


def create_api_server(backend, host="127.0.0.1", port=8000, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None, verbose=False, dual_stack=False, api_mode="all"):
    return ModelAPIServer(
        host,
        port,
        ModelAPIService(backend, model_id=model_id, api_key=api_key),
        verbose=verbose,
        dual_stack=dual_stack,
        api_mode=api_mode,
    )


def serve_api(backend, host="127.0.0.1", port=8000, model_id="qwen2.5-coder-1.5b-gold25k", api_key=None, verbose=True, api_mode="openai"):
    server = create_api_server(
        backend,
        host=host,
        port=port,
        model_id=model_id,
        api_key=api_key,
        verbose=verbose,
        dual_stack=True,
        api_mode=api_mode,
    )
    bound_host, bound_port = server.server_address
    addrs = [f"http://{bound_host}:{bound_port}"]
    if len(server.sockets) > 1:
        addrs.append(f"http://[::1]:{bound_port}")
    desc = "OpenAI Chat Engine" if api_mode == "openai" else "FastAPI 3-way API (OpenAI Chat, OpenAI Responses, Anthropic Messages)"
    print(f"Serving {desc} on {' and '.join(addrs)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(prog="gptmodel-serve")
    parser.add_argument("--checkpoint", default="checkpoints/qwen2.5_coder_gold25k_best.pt")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--model-id", default="qwen2.5-coder-1.5b-gold25k")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-mode", choices=["openai", "all"], default="openai")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=4096)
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
        api_mode=args.api_mode,
    )


if __name__ == "__main__":
    main()
