import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gptmodel.serving import BaseModelBackend, ModelEngine, create_api_server


class RecordingProvider(BaseModelBackend):
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt):
        if self.responses:
            return self.responses.pop(0)
        return "ok"

    def chat(self, messages):
        self.calls.append([dict(m) for m in messages])
        return self.generate(messages[-1].get("content", "") if messages else "")

    def chat_with_options(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None):
        self.calls.append([dict(m) for m in messages])
        return self.generate(messages[-1].get("content", "") if messages else "")

    def stream_chat(self, messages, max_tokens=None, temperature=None, top_p=None, stop=None):
        text = self.chat_with_options(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
        if not text:
            return
        mid = max(1, len(text) // 2)
        yield text[:mid]
        if mid < len(text):
            yield text[mid:]


def _http_request(url, method="GET", body=None, headers=None):
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = body
        hdrs.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, method=method, headers=hdrs)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers, resp.read().decode("utf-8")
    except HTTPError as err:
        return err.code, err.headers, err.read().decode("utf-8")


def _parse_sse(raw):
    events = []
    cur_event = None
    data_lines = []
    for line in raw.splitlines():
        if line == "":
            if cur_event is not None or data_lines:
                payload = "\n".join(data_lines)
                events.append((cur_event, payload))
                cur_event = None
                data_lines = []
            continue
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if cur_event is not None or data_lines:
        events.append((cur_event, "\n".join(data_lines)))
    return events


def _start_test_server(provider, api_key=None, model_id="test-model"):
    server = create_api_server(provider, host="127.0.0.1", port=0, model_id=model_id, api_key=api_key)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, thread, f"http://{host}:{port}"


class TestThreeWayAPIServer(unittest.TestCase):
    def test_health_models_cors_and_auth(self):
        provider = RecordingProvider(["hello"])
        server, thread, base = _start_test_server(provider, api_key="secret-key", model_id="qwen-test")
        try:
            status, headers, raw = _http_request(f"{base}/health")
            self.assertEqual(status, 200)
            body = json.loads(raw)
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["model"], "qwen-test")
            self.assertEqual(set(body["apis"]), {"chat_completions", "responses", "anthropic_messages"})

            status, headers, _ = _http_request(f"{base}/v1/chat/completions", method="OPTIONS")
            self.assertEqual(status, 204)
            self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")

            status, _, raw = _http_request(f"{base}/v1/models")
            self.assertEqual(status, 401)
            self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")

            status, _, raw = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={"model": "qwen-test", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(status, 401)
            err = json.loads(raw)
            self.assertEqual(err["type"], "error")
            self.assertEqual(err["error"]["type"], "authentication_error")

            status, _, raw = _http_request(f"{base}/v1/models", headers={"Authorization": "Bearer secret-key"})
            self.assertEqual(status, 200)
            models = json.loads(raw)
            self.assertEqual(models["object"], "list")
            self.assertEqual(models["data"][0]["id"], "qwen-test")

            status, _, raw = _http_request(f"{base}/v1/models/qwen-test", headers={"x-api-key": "secret-key"})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["id"], "qwen-test")

            status, _, _ = _http_request(f"{base}/v1/models/unknown", headers={"x-api-key": "secret-key"})
            self.assertEqual(status, 404)

            status, _, _ = _http_request(
                f"{base}/v1/chat/completions",
                method="POST",
                body="{bad json",
                headers={"Authorization": "Bearer secret-key"},
            )
            self.assertEqual(status, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_openai_chat_completions_and_tools_and_stream(self):
        tool_resp = '<tool_call>\n{"name": "read_file", "arguments": {"path": "app.py"}}\n</tool_call>'
        provider = RecordingProvider([tool_resp, "File looks good.", "Streamed reply"])
        server, thread, base = _start_test_server(provider)
        try:
            tools = [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }]
            status, _, raw = _http_request(
                f"{base}/v1/chat/completions",
                method="POST",
                body={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Inspect app.py"}],
                    "tools": tools,
                },
            )
            self.assertEqual(status, 200)
            res = json.loads(raw)
            self.assertEqual(res["object"], "chat.completion")
            self.assertEqual(res["choices"][0]["finish_reason"], "tool_calls")
            tc = res["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(tc["function"]["name"], "read_file")
            self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "app.py"})
            self.assertEqual(provider.calls[0][0]["role"], "system")
            self.assertIn("read_file", provider.calls[0][0]["content"])

            status, _, raw = _http_request(
                f"{base}/v1/chat/completions",
                method="POST",
                body={
                    "model": "test-model",
                    "messages": [
                        {"role": "user", "content": "Inspect app.py"},
                        res["choices"][0]["message"],
                        {"role": "tool", "tool_call_id": tc["id"], "content": "print(1)"},
                    ],
                },
            )
            self.assertEqual(status, 200)
            res2 = json.loads(raw)
            self.assertEqual(res2["choices"][0]["finish_reason"], "stop")
            self.assertEqual(res2["choices"][0]["message"]["content"], "File looks good.")
            self.assertIn("<|tool_response|>", provider.calls[1][-1]["content"])

            status, _, raw = _http_request(
                f"{base}/v1/chat/completions",
                method="POST",
                body={
                    "model": "test-model",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": "Say hi"}],
                },
            )
            self.assertEqual(status, 200)
            sse = _parse_sse(raw)
            self.assertEqual(sse[-1][1], "[DONE]")
            chunks = [json.loads(d) for _, d in sse[:-1]]
            content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            self.assertEqual(content, "Streamed reply")
            self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
            self.assertIn("usage", chunks[-1])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_openai_responses_state_tools_and_stream(self):
        fc_resp = '<tool_call>\n{"name": "run_cmd", "arguments": {"cmd": "ls"}}\n</tool_call>'
        provider = RecordingProvider([fc_resp, "Directory listed.", "Streamed response text"])
        server, thread, base = _start_test_server(provider)
        try:
            tools = [{
                "type": "function",
                "name": "run_cmd",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }]
            status, _, raw = _http_request(
                f"{base}/v1/responses",
                method="POST",
                body={
                    "model": "test-model",
                    "instructions": "Be concise.",
                    "tools": tools,
                    "input": "List files",
                },
            )
            self.assertEqual(status, 200)
            r1 = json.loads(raw)
            self.assertEqual(r1["object"], "response")
            self.assertEqual(r1["status"], "completed")
            fc = r1["output"][0]
            self.assertEqual(fc["type"], "function_call")
            self.assertEqual(fc["name"], "run_cmd")
            self.assertEqual(json.loads(fc["arguments"]), {"cmd": "ls"})

            status, _, raw_get = _http_request(f"{base}/v1/responses/{r1['id']}")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw_get)["id"], r1["id"])

            status, _, _ = _http_request(f"{base}/v1/responses/resp_does_not_exist")
            self.assertEqual(status, 404)

            status, _, raw = _http_request(
                f"{base}/v1/responses",
                method="POST",
                body={
                    "model": "test-model",
                    "previous_response_id": r1["id"],
                    "input": [{"type": "function_call_output", "call_id": fc["call_id"], "output": "README.md"}],
                },
            )
            self.assertEqual(status, 200)
            r2 = json.loads(raw)
            self.assertEqual(r2["previous_response_id"], r1["id"])
            self.assertEqual(r2["output_text"], "Directory listed.")
            self.assertGreaterEqual(len(provider.calls[1]), 4)
            self.assertIn("README.md", provider.calls[1][-1]["content"])

            status, _, raw_sse = _http_request(
                f"{base}/v1/responses",
                method="POST",
                body={"model": "test-model", "stream": True, "input": "Stream test"},
            )
            self.assertEqual(status, 200)
            sse = _parse_sse(raw_sse)
            ev_names = [name for name, _ in sse]
            self.assertIn("response.created", ev_names)
            self.assertIn("response.in_progress", ev_names)
            self.assertIn("response.output_text.delta", ev_names)
            self.assertIn("response.completed", ev_names)
            deltas = "".join(json.loads(d)["delta"] for name, d in sse if name == "response.output_text.delta")
            self.assertEqual(deltas, "Streamed response text")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_anthropic_messages_thinking_tools_count_tokens_and_stream(self):
        think_tool = '<think>Need to inspect file first.</think>\n<tool_call>\n{"name": "read", "arguments": {"file": "a.py"}}\n</tool_call>'
        provider = RecordingProvider([think_tool, "<think>All clear.</think>\nLooks valid.", "Hello stream"])
        server, thread, base = _start_test_server(provider)
        try:
            count_status, _, count_raw = _http_request(
                f"{base}/v1/messages/count_tokens",
                method="POST",
                body={
                    "model": "test-model",
                    "system": "System prompt",
                    "messages": [{"role": "user", "content": "Check a.py"}],
                },
            )
            self.assertEqual(count_status, 200)
            self.assertGreater(json.loads(count_raw)["input_tokens"], 0)

            status, _, raw = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "test-model",
                    "max_tokens": 256,
                    "system": "Use tools carefully.",
                    "tools": [{
                        "name": "read",
                        "description": "Read a file",
                        "input_schema": {"type": "object", "properties": {"file": {"type": "string"}}},
                    }],
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "Check a.py"}]}],
                },
            )
            self.assertEqual(status, 200)
            m1 = json.loads(raw)
            self.assertEqual(m1["type"], "message")
            self.assertEqual(m1["stop_reason"], "tool_use")
            btypes = [b["type"] for b in m1["content"]]
            self.assertEqual(btypes, ["thinking", "tool_use"])
            tool_block = m1["content"][1]
            self.assertEqual(tool_block["name"], "read")
            self.assertEqual(tool_block["input"], {"file": "a.py"})

            status, _, raw = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "test-model",
                    "max_tokens": 256,
                    "messages": [
                        {"role": "user", "content": "Check a.py"},
                        {"role": "assistant", "content": m1["content"]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_block["id"], "content": "x = 1"}]},
                    ],
                },
            )
            self.assertEqual(status, 200)
            m2 = json.loads(raw)
            self.assertEqual(m2["stop_reason"], "end_turn")
            self.assertEqual(m2["content"][0]["type"], "thinking")
            self.assertEqual(m2["content"][1]["type"], "text")
            self.assertEqual(m2["content"][1]["text"], "Looks valid.")

            status, _, raw_sse = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "test-model",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            self.assertEqual(status, 200)
            sse = _parse_sse(raw_sse)
            ev_names = [n for n, _ in sse]
            self.assertIn("message_start", ev_names)
            self.assertIn("content_block_start", ev_names)
            self.assertIn("content_block_delta", ev_names)
            self.assertIn("message_delta", ev_names)
            self.assertEqual(ev_names[-1], "message_stop")
            text = "".join(
                json.loads(d)["delta"].get("text", "")
                for n, d in sse
                if n == "content_block_delta" and json.loads(d)["delta"].get("type") == "text_delta"
            )
            self.assertEqual(text, "Hello stream")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_qwen_tokenizer_special_tokens_and_local_gpt_end_to_end(self):
        from gptmodel.core.model import GPT
        from gptmodel.tokenization import QwenTokenizer

        with tempfile.TemporaryDirectory() as tmp:
            tok_dir = Path(tmp)
            bs = (
                list(range(ord("!"), ord("~") + 1))
                + list(range(ord("¡"), ord("¬") + 1))
                + list(range(ord("®"), ord("ÿ") + 1))
            )
            cs = bs[:]
            n = 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            b2u = dict(zip(bs, [chr(x) for x in cs]))
            vocab_clean = {b2u[b]: b for b in range(256)}
            (tok_dir / "vocab.json").write_text(json.dumps(vocab_clean), encoding="utf-8")
            (tok_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
            tok_cfg = {
                "added_tokens": [
                    {"id": 151643, "content": "<|endoftext|>", "special": True},
                    {"id": 151644, "content": "<|im_start|>", "special": True},
                    {"id": 151645, "content": "<|im_end|>", "special": True},
                    {"id": 151657, "content": "<tool_call>", "special": False},
                    {"id": 151658, "content": "</tool_call>", "special": False},
                ]
            }
            (tok_dir / "tokenizer.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

            qtok = QwenTokenizer.load(str(tok_dir), register_atomic=False)
            sample = "<|im_start|>user\nmcp__computer-use__list_dir<tool_call>x</tool_call><|im_end|>"
            ids = qtok.encode(sample)
            self.assertEqual(ids[0], qtok.im_start_id)
            self.assertIn(qtok.tool_call_start_id, ids)
            self.assertIn(qtok.tool_call_end_id, ids)
            self.assertEqual(ids[-1], qtok.im_end_id)
            self.assertEqual(qtok.decode(ids, skip_special=False), sample)
            self.assertEqual(qtok.decode(ids), "user\nmcp__computer-use__list_dir<tool_call>x</tool_call>")
            self.assertEqual(qtok.decode(ids, skip_special=True), "user\nmcp__computer-use__list_dir<tool_call>x</tool_call>")

            model = GPT(
                vocab_size=max(300, qtok.vocab_size + 16),
                pad_id=qtok.pad_id,
                embed_size=32,
                num_layers=1,
                heads=2,
                kv_heads=1,
                max_length=64,
                use_moe=False,
            )
            provider = ModelEngine(
                model=model,
                tokenizer=qtok,
                device="cpu",
                max_new_tokens=4,
                temperature=0.0,
            )
            server, thread, base = _start_test_server(provider, model_id="local-gpt-tiny")
            try:
                s1, _, r1 = _http_request(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "local-gpt-tiny", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(s1, 200)
                self.assertEqual(json.loads(r1)["object"], "chat.completion")

                s2, _, r2 = _http_request(
                    f"{base}/v1/responses",
                    method="POST",
                    body={"model": "local-gpt-tiny", "max_output_tokens": 3, "stream": True, "input": "hi"},
                )
                self.assertEqual(s2, 200)
                sse2 = _parse_sse(r2)
                self.assertEqual(sse2[-1][0], "response.completed")

                s3, _, r3 = _http_request(
                    f"{base}/v1/messages",
                    method="POST",
                    body={"model": "local-gpt-tiny", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(s3, 200)
                self.assertEqual(json.loads(r3)["type"], "message")

                long_text = " ".join(["token"] * 120)
                s4, _, r4 = _http_request(
                    f"{base}/v1/messages?beta=true",
                    method="POST",
                    body={"model": "local-gpt-tiny", "max_tokens": 200, "messages": [{"role": "user", "content": long_text}]},
                )
                self.assertEqual(s4, 200)
                self.assertEqual(json.loads(r4)["type"], "message")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_chunked_gzip_head_and_claude_zcode_payloads(self):
        import socket
        import zlib
        from urllib.parse import urlparse

        provider = RecordingProvider([
            "Claude Code compatible reply.",
            "zcode compatible reply.",
            "gzip reply",
        ])
        server, thread, base = _start_test_server(provider, model_id="qwen-local")
        try:
            s_head, _, _ = _http_request(f"{base}/health", method="HEAD")
            self.assertEqual(s_head, 200)
            s_v1, _, b_v1 = _http_request(f"{base}/v1", method="GET")
            self.assertEqual(s_v1, 200)
            self.assertEqual(json.loads(b_v1)["status"], "ok")

            parsed = urlparse(base)
            payload_bytes = json.dumps({
                "model": "claude-sonnet-4-5",
                "max_tokens": 128,
                "stream": True,
                "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
                "tools": [{"name": f"tool_{i}", "description": "desc " * 60, "input_schema": {"type": "object", "properties": {}}} for i in range(8)],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}],
            }).encode("utf-8")
            chunk = f"{len(payload_bytes):X}\r\n".encode("ascii") + payload_bytes + b"\r\n0\r\n\r\n"
            req_raw = (
                f"POST /v1/messages?beta=true HTTP/1.1\r\n"
                f"Host: {parsed.hostname}:{parsed.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + chunk
            with socket.create_connection((parsed.hostname, parsed.port), timeout=10) as sock:
                sock.sendall(req_raw)
                resp_chunks = []
                while True:
                    part = sock.recv(4096)
                    if not part:
                        break
                    resp_chunks.append(part)
            full_resp = b"".join(resp_chunks).decode("utf-8")
            self.assertIn("HTTP/1.1 200 OK", full_resp)
            _, _, sse_raw = full_resp.partition("\r\n\r\n")
            sse_c = _parse_sse(sse_raw)
            ev_c = [n for n, _ in sse_c]
            self.assertEqual(ev_c[0], "message_start")
            self.assertEqual(ev_c[-1], "message_stop")
            joined_c = "".join(
                json.loads(d)["delta"].get("text", "")
                for n, d in sse_c
                if n == "content_block_delta" and json.loads(d)["delta"].get("type") == "text_delta"
            )
            self.assertEqual(joined_c, "Claude Code compatible reply.")

            s_z, _, b_z = _http_request(
                f"{base}/v1/responses",
                method="POST",
                body={
                    "model": "gpt-5",
                    "stream": True,
                    "input": [
                        {"type": "reasoning", "id": "rs_1", "summary": []},
                        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be precise."}]},
                        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "status?"}]},
                    ],
                },
            )
            self.assertEqual(s_z, 200)
            sse_z = _parse_sse(b_z)
            self.assertEqual(sse_z[-1][0], "response.completed")
            self.assertEqual(json.loads(sse_z[-1][1])["response"]["output_text"], "zcode compatible reply.")

            gz_body = zlib.compress(json.dumps({
                "model": "qwen-local",
                "messages": [{"role": "user", "content": "gzip test"}],
            }).encode("utf-8"), wbits=16 + zlib.MAX_WBITS)
            from urllib.request import Request, urlopen
            req_gz = Request(
                f"{base}/v1/chat/completions",
                data=gz_body,
                headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                method="POST",
            )
            with urlopen(req_gz, timeout=10) as r_gz:
                self.assertEqual(r_gz.status, 200)
                self.assertEqual(json.loads(r_gz.read().decode("utf-8"))["choices"][0]["message"]["content"], "gzip reply")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_toolcall_tags_windows_backslash_fuzzy_name_and_speak_fallback(self):
        provider = RecordingProvider([
            '<toolcall>\n{"name": "runshell", "arguments": {"command": "dir D:\\"}}\n</toolcall>',
            '{"name": "runshell", "arguments": {"command": "dir D:\\"}}',
            '<tools>\n{"name": "Speak", "arguments": {"message": "Ready to help."}}\n</tools>',
            '<toolcall>broken</toolcall>',
        ])
        server, thread, base = _start_test_server(provider, model_id="qwen-local")
        try:
            chat_tools = [{"type": "function", "function": {"name": "run_shell", "description": "Run shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
            s1, _, raw1 = _http_request(
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "qwen-local", "tools": chat_tools, "stream": True, "messages": [{"role": "user", "content": "list all directory in D"}]},
            )
            self.assertEqual(s1, 200)
            sse1 = _parse_sse(raw1)
            chunks1 = [json.loads(d) for _, d in sse1 if d != "[DONE]"]
            content1 = "".join(c["choices"][0]["delta"].get("content", "") or "" for c in chunks1)
            self.assertEqual(content1, "")
            tc_deltas = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks1 if c["choices"][0]["delta"].get("tool_calls")]
            self.assertEqual(tc_deltas[0]["function"]["name"], "run_shell")
            self.assertEqual(json.loads(tc_deltas[1]["function"]["arguments"]), {"command": "dir D:\\"})
            self.assertEqual(chunks1[-1]["choices"][0]["finish_reason"], "tool_calls")

            resp_tools = [{"type": "function", "name": "run_shell", "description": "Run shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
            s2, _, raw2 = _http_request(
                f"{base}/v1/responses",
                method="POST",
                body={"model": "qwen-local", "tools": resp_tools, "stream": True, "input": "list all directory in D"},
            )
            self.assertEqual(s2, 200)
            sse2 = _parse_sse(raw2)
            self.assertIn("response.function_call_arguments.done", [n for n, _ in sse2])
            completed2 = json.loads(sse2[-1][1])["response"]
            self.assertEqual(completed2["output"][0]["type"], "function_call")
            self.assertEqual(completed2["output"][0]["name"], "run_shell")
            self.assertEqual(json.loads(completed2["output"][0]["arguments"]), {"command": "dir D:\\"})

            ant_tools = [{"name": "Bash", "description": "Run bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}]
            s3, _, raw3 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={"model": "claude-sonnet-4-5", "max_tokens": 64, "tools": ant_tools, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(s3, 200)
            sse3 = _parse_sse(raw3)
            text3 = "".join(
                json.loads(d)["delta"].get("text", "")
                for n, d in sse3
                if n == "content_block_delta" and json.loads(d)["delta"].get("type") == "text_delta"
            )
            self.assertEqual(text3, "Ready to help.")
            self.assertNotIn("tool_use", raw3)

            s4, _, raw4 = _http_request(
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "qwen-local", "tools": chat_tools, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(s4, 200)
            d4 = json.loads(raw4)
            self.assertNotIn("<toolcall>", d4["choices"][0]["message"]["content"])
            self.assertTrue(len(d4["choices"][0]["message"]["content"]) > 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_claude_agent_thinking_only_and_oversized_tools_schema(self):
        provider = RecordingProvider([
            '<think>Internal step only.</think>',
            '<tool_call>{"name": "LS", "arguments": {"path": "~/Desktop", "command": "ls", "pattern": "*"}}</tool_call>',
        ])
        server, thread, base = _start_test_server(provider, model_id="qwen-local")
        try:
            tools = [
                {"name": "LS", "description": "List directory. " * 30, "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "verbose " * 20}}, "required": ["path"]}},
                *[{"name": f"Extra{i}", "description": "Extra tool " * 40, "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}} for i in range(16)],
            ]
            s1, _, raw1 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "stream": True,
                    "system": "System preamble. " * 400,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "how list all directory in my Desktop"}],
                },
            )
            self.assertEqual(s1, 200)
            sse1 = _parse_sse(raw1)
            text_deltas = [
                json.loads(d)["delta"].get("text", "")
                for n, d in sse1
                if n == "content_block_delta" and json.loads(d)["delta"].get("type") == "text_delta"
            ]
            self.assertEqual("".join(text_deltas), "Internal step only.")
            sys_msg = provider.calls[0][0]["content"]
            self.assertIn("Available functions", sys_msg)
            self.assertLess(len(sys_msg), 9000)

            s2, _, raw2 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "list my Desktop"}],
                },
            )
            self.assertEqual(s2, 200)
            res2 = json.loads(raw2)
            self.assertEqual(res2["stop_reason"], "tool_use")
            self.assertEqual(res2["content"][0]["name"], "LS")
            self.assertEqual(res2["content"][0]["input"], {"path": "~/Desktop"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_official_openai_and_anthropic_sdks(self):
        import anthropic
        import openai

        provider = RecordingProvider([
            "Hello from Chat SDK.",
            "Streamed chat delta.",
            '<tool_call>{"name": "LS", "arguments": {"path": "C:\\\\Users\\\\Desktop"}}</tool_call>',
            "Responses API reply.",
            "Streamed responses text.",
            '<think>Inspecting first.</think>\n<tool_call>{"name": "LS", "arguments": {"path": "D:\\\\"}}</tool_call>',
            "<think>Thinking stream.</think>\nFinal streamed answer.",
        ])
        server, thread, base = _start_test_server(provider, api_key="secret-sdk", model_id="qwen-sdk")
        try:
            oai = openai.OpenAI(base_url=f"{base}/v1", api_key="secret-sdk")

            chat_res = oai.chat.completions.create(
                model="qwen-sdk",
                messages=[{"role": "user", "content": "hi"}],
            )
            self.assertEqual(chat_res.choices[0].message.content, "Hello from Chat SDK.")

            stream_chunks = list(oai.chat.completions.create(
                model="qwen-sdk",
                messages=[{"role": "user", "content": "stream"}],
                stream=True,
                stream_options={"include_usage": True},
            ))
            stream_text = "".join(c.choices[0].delta.content or "" for c in stream_chunks if c.choices)
            self.assertEqual(stream_text, "Streamed chat delta.")
            self.assertIsNotNone(stream_chunks[-1].usage)

            oai_tools = [{"type": "function", "function": {"name": "LS", "description": "List", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
            tc_chunks = list(oai.chat.completions.create(
                model="qwen-sdk",
                messages=[{"role": "user", "content": "list desktop"}],
                tools=oai_tools,
                stream=True,
            ))
            fn_names = [
                tc.function.name
                for ch in tc_chunks
                for c in ch.choices
                for tc in (c.delta.tool_calls or [])
                if tc.function and tc.function.name
            ]
            fn_args = "".join(
                tc.function.arguments or ""
                for ch in tc_chunks
                for c in ch.choices
                for tc in (c.delta.tool_calls or [])
                if tc.function
            )
            self.assertEqual(fn_names, ["LS"])
            self.assertEqual(json.loads(fn_args), {"path": "C:\\Users\\Desktop"})

            resp = oai.responses.create(model="qwen-sdk", input="hello")
            self.assertEqual(resp.output_text, "Responses API reply.")

            ev_types = []
            resp_stream = oai.responses.create(model="qwen-sdk", input="stream", stream=True)
            for ev in resp_stream:
                ev_types.append(ev.type)
            self.assertIn("response.completed", ev_types)

            ant_client = anthropic.Anthropic(base_url=base, api_key="secret-sdk")
            ant_tools = [{"name": "LS", "description": "List", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
            tok_count = ant_client.messages.count_tokens(
                model="claude-sonnet-4-5",
                messages=[{"role": "user", "content": "hello world"}],
            )
            self.assertGreater(tok_count.input_tokens, 0)

            msg = ant_client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=128,
                tools=ant_tools,
                messages=[{"role": "user", "content": "inspect"}],
            )
            self.assertEqual(msg.stop_reason, "tool_use")
            self.assertEqual([b.type for b in msg.content], ["thinking", "tool_use"])
            self.assertEqual(msg.content[1].input, {"path": "D:\\"})

            with ant_client.messages.stream(
                model="claude-sonnet-4-5",
                max_tokens=128,
                messages=[{"role": "user", "content": "stream"}],
            ) as stream:
                streamed_txt = "".join(stream.text_stream)
                final_msg = stream.get_final_message()
            self.assertEqual(streamed_txt, "Final streamed answer.")
            self.assertEqual(final_msg.stop_reason, "end_turn")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_functioncall_single_quotes_and_truncated_plan_mode(self):
        provider = RecordingProvider([
            '<functioncall> {"name": "Write", "arguments": \'{"file_path": "app.py", "content": "from flask import Flask\\napp = Flask(__name__)"}\'} <|endoftext|>',
            '<functioncall> {"name": "Write", "arguments": \'{"file_path": "app.py", "content": "ok"}\'} <|endoftext|>',
            '<functioncall> {"name": "EnterPlanMode",',
            '<tool_call> {"name": "Bash",',
            '<think>Need python version.</think>\n{"name": "Bash", "arguments": {"command": "py --version"}}',
        ])
        server, thread, base = _start_test_server(provider, model_id="qwen-fc")
        try:
            tools = [
                {"name": "Write", "description": "Write file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}},
                {"name": "Bash", "description": "Run bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
                {"name": "EnterPlanMode", "description": "Plan mode", "input_schema": {"type": "object", "properties": {}}},
            ]
            s1, _, raw1 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "Write hello world api in python flask and test and run that"}],
                },
            )
            self.assertEqual(s1, 200)
            res1 = json.loads(raw1)
            self.assertEqual(res1["stop_reason"], "tool_use")
            self.assertEqual(res1["content"][0]["name"], "Write")
            self.assertEqual(res1["content"][0]["input"]["file_path"], "app.py")

            s2, _, raw2 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "stream": True,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "Write hello world api in python flask"}],
                },
            )
            self.assertEqual(s2, 200)
            sse2 = _parse_sse(raw2)
            text2 = "".join(
                json.loads(d)["delta"].get("text", "")
                for n, d in sse2
                if n == "content_block_delta" and json.loads(d)["delta"].get("type") == "text_delta"
            )
            self.assertEqual(text2, "")
            tu2 = [
                json.loads(d)["content_block"]
                for n, d in sse2
                if n == "content_block_start" and json.loads(d)["content_block"].get("type") == "tool_use"
            ]
            self.assertEqual(len(tu2), 1)
            self.assertEqual(tu2[0]["name"], "Write")

            s3, _, raw3 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "Write hello world api"}],
                },
            )
            self.assertEqual(s3, 200)
            res3 = json.loads(raw3)
            self.assertEqual(res3["stop_reason"], "tool_use")
            self.assertEqual(res3["content"][0]["name"], "EnterPlanMode")
            self.assertEqual(res3["content"][0]["input"], {})

            s4, _, raw4 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "run tests"}],
                },
            )
            self.assertEqual(s4, 200)
            res4 = json.loads(raw4)
            self.assertNotIn('"name":', json.dumps(res4))

            s5, _, raw5 = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 128,
                    "stream": True,
                    "tools": tools,
                    "messages": [{"role": "user", "content": "check python"}],
                },
            )
            self.assertEqual(s5, 200)
            sse5 = _parse_sse(raw5)
            text5 = "".join(
                json.loads(d)["delta"].get("text", "")
                for n, d in sse5
                if n == "content_block_delta" and json.loads(d)["delta"].get("type") == "text_delta"
            )
            self.assertEqual(text5, "")
            tu5 = [
                json.loads(d)["content_block"]
                for n, d in sse5
                if n == "content_block_start" and json.loads(d)["content_block"].get("type") == "tool_use"
            ]
            self.assertEqual(len(tu5), 1)
            self.assertEqual(tu5[0]["name"], "Bash")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_canonical_openai_mode_and_litellm_gateway(self):
        import os
        from fastapi.testclient import TestClient
        from gptmodel.serving import write_litellm_config

        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY"] = "true"
        import litellm
        litellm.use_chat_completions_url_for_anthropic_messages = True
        from litellm.proxy import proxy_server

        provider = RecordingProvider([
            '<|think|>Need directory listing.</|think|>\n<tool_call>{"name": "LS", "arguments": {"path": "D:\\\\"}}</tool_call>',
            "Hello from OpenAI engine.",
            "Responses gateway reply.",
            '<tool_call>{"name": "LS", "arguments": {"path": "C:\\\\"}}</tool_call>',
        ])
        server = create_api_server(provider, host="127.0.0.1", port=0, model_id="qwen-canon", api_mode="openai")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        base = f"http://{host}:{port}"
        try:
            s_h, _, raw_h = _http_request(f"{base}/health")
            self.assertEqual(s_h, 200)
            self.assertEqual(json.loads(raw_h)["apis"], ["chat_completions", "responses"])

            s_m, _, _ = _http_request(
                f"{base}/v1/messages",
                method="POST",
                body={"model": "claude-sonnet-4-5", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertIn(s_m, (404, 405))

            with tempfile.TemporaryDirectory() as td:
                cfg_path = str(Path(td) / "litellm.yaml")
                write_litellm_config(cfg_path, f"{base}/v1", model_id="qwen-canon")
                os.environ["CONFIG_FILE_PATH"] = cfg_path
                with TestClient(proxy_server.app) as client:
                    ant_tools = [{"name": "LS", "description": "List", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
                    r_ant = client.post(
                        "/v1/messages",
                        json={"model": "claude-sonnet-4-5", "max_tokens": 64, "tools": ant_tools, "messages": [{"role": "user", "content": "list D"}]},
                    )
                    self.assertEqual(r_ant.status_code, 200)
                    d_ant = r_ant.json()
                    self.assertEqual(d_ant["stop_reason"], "tool_use")
                    tu = [b for b in d_ant["content"] if b.get("type") == "tool_use"]
                    self.assertEqual(tu[0]["name"], "LS")
                    self.assertEqual(tu[0]["input"], {"path": "D:\\"})

                    r_oai = client.post(
                        "/v1/chat/completions",
                        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r_oai.status_code, 200)
                    self.assertEqual(r_oai.json()["choices"][0]["message"]["content"], "Hello from OpenAI engine.")

                    r_rsp = client.post(
                        "/v1/responses",
                        json={"model": "gpt-4o", "input": "hi"},
                    )
                    self.assertEqual(r_rsp.status_code, 200)
                    self.assertIn("Responses gateway reply.", json.dumps(r_rsp.json()))

                    r_gem = client.post(
                        "/v1beta/models/gemini-2.5-flash:generateContent",
                        json={
                            "tools": [{"functionDeclarations": [{"name": "LS", "description": "List", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]}],
                            "contents": [{"role": "user", "parts": [{"text": "list C"}]}],
                        },
                    )
                    self.assertEqual(r_gem.status_code, 200)
                    parts = r_gem.json()["candidates"][0]["content"]["parts"]
                    fcs = [p["functionCall"] for p in parts if "functionCall" in p]
                    self.assertEqual(fcs[0]["name"], "LS")
                    self.assertEqual(fcs[0]["args"], {"path": "C:\\"})
        finally:
            os.environ.pop("CONFIG_FILE_PATH", None)
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_system_reminder_stripping_and_context_trimming(self):
        from gptmodel.core.model import GPT
        from gptmodel.serving.protocols import anthropic_to_internal, openai_chat_to_internal
        from gptmodel.tokenization import QwenTokenizer

        huge_skills = "<system-reminder>\nThe following skills are available for use with the Skill tool:\n" + ("update-config before/after X " * 120) + "\n</system-reminder>"
        ant_msgs = anthropic_to_internal({
            "system": "Header instruction. " * 200,
            "tools": [{"name": "LS", "description": "List", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "List files and directories in Desktop"}, {"type": "text", "text": huge_skills}]}],
        })
        self.assertNotIn("skills are available", ant_msgs[1]["content"].lower())
        self.assertIn("List files and directories in Desktop", ant_msgs[1]["content"])

        oai_msgs = openai_chat_to_internal({
            "tools": [{"type": "function", "function": {"name": "LS", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
            "messages": [
                {"role": "system", "content": "Huge system rules. " * 250},
                {"role": "user", "content": "List files and directories in Desktop\n" + huge_skills},
            ],
        })
        self.assertLess(len(oai_msgs[0]["content"]), 3200)
        self.assertNotIn("skills are available", oai_msgs[1]["content"].lower())
        self.assertIn("List files and directories in Desktop", oai_msgs[1]["content"])

        qwen_dir = ROOT / "checkpoints" / "qwen2.5_coder_1.5b"
        if qwen_dir.is_dir():
            qtok = QwenTokenizer.load(str(qwen_dir))
            model = GPT(vocab_size=qtok.vocab_size, pad_id=qtok.pad_id, embed_size=32, num_layers=1, heads=2, kv_heads=1, max_length=64, use_moe=False)
            eng = ModelEngine(model=model, tokenizer=qtok, device="cpu", max_new_tokens=4, context_length=8192)
            self.assertEqual(eng.model.max_length, 64)
            trimmed = eng._trim_messages_to_budget([
                {"role": "system", "content": "System tools"},
                {"role": "user", "content": "old turn " * 40},
                {"role": "assistant", "content": "old reply " * 40},
                {"role": "user", "content": "List files and directories in Desktop"},
            ], eff_max=16)
            self.assertEqual(trimmed[0]["role"], "system")
            self.assertEqual(trimmed[-1]["content"], "List files and directories in Desktop")


if __name__ == "__main__":
    unittest.main()
