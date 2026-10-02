import base64
import binascii
import hashlib
import importlib
import json
import os
import random
import smtplib
import sys
import time
import urllib.request
import uuid
from email.mime.text import MIMEText

PROTOCOL_VERSION = "2024-11-05"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602


def _text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)


class MCPServer:
    def __init__(self, name="myagent-mcp-server", version="0.1"):
        self.name = name
        self.version = version
        self._tools = {}

    def register_tool(self, fn, name=None, description="", input_schema=None):
        name = name or fn.__name__
        self._tools[name] = {
            "name": name,
            "description": description,
            "inputSchema": input_schema or {"type": "object", "properties": {}, "required": []},
            "fn": fn,
        }
        return fn

    def tool(self, name=None, description="", input_schema=None):
        def decorator(fn):
            return self.register_tool(fn, name=name, description=description, input_schema=input_schema)

        return decorator

    def unregister_tool(self, name):
        self._tools.pop(name, None)

    def tool_names(self):
        return list(self._tools.keys())

    def tool_specs(self):
        return [
            {"name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"]}
            for t in self._tools.values()
        ]

    def call_tool(self, name, arguments=None):
        entry = self._tools.get(name)
        if entry is None:
            raise KeyError(f"unknown tool: {name}")
        return entry["fn"](**(arguments or {}))

    def _tool_result(self, value, is_error=False):
        return {
            "content": [{"type": "text", "text": _text(value)}],
            "isError": is_error,
        }

    def handle_request(self, request):
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}

        if method == "initialize":
            return self._response(req_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": self.name, "version": self.version},
            })

        if method == "ping":
            return self._response(req_id, {})

        if method == "tools/list":
            return self._response(req_id, {"tools": self.tool_specs()})

        if method == "tools/call":
            try:
                name = params.get("name")
                if not isinstance(name, str):
                    raise KeyError("tools/call requires a tool name")
                result = self.call_tool(name, params.get("arguments"))
                return self._response(req_id, self._tool_result(result))
            except Exception as e:
                return self._response(req_id, self._tool_result(str(e), is_error=True))

        if method == "resources/list":
            return self._response(req_id, {"resources": []})

        if method == "prompts/list":
            return self._response(req_id, {"prompts": []})

        if req_id is None:
            return None

        return self._error_response(req_id, JSONRPC_METHOD_NOT_FOUND, f"method not found: {method}")

    def _response(self, req_id, result):
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _error_response(self, req_id, code, message):
        if req_id is None:
            return None
        payload = self._error_payload(code, message)
        payload["id"] = req_id
        return payload

    def _error_payload(self, code, message):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": code, "message": message}}

    def serve(self, stdin=None, stdout=None):
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout

        for line in stdin:
            line = line.strip()
            if not line:
                continue

            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                self._write(stdout, self._error_payload(JSONRPC_PARSE_ERROR, "parse error"))
                continue

            if not isinstance(request, dict) or "method" not in request:
                req_id = request.get("id") if isinstance(request, dict) else None
                payload = self._error_payload(JSONRPC_INVALID_REQUEST, "invalid request")
                payload["id"] = req_id
                self._write(stdout, payload)
                continue

            response = self.handle_request(request)
            if response is not None:
                self._write(stdout, response)

    def _write(self, stdout, message):
        stdout.write(json.dumps(message) + "\n")
        stdout.flush()


def _tool_echo(message):
    return message


def _tool_current_time():
    return {"unix": time.time(), "iso": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def _tool_generate_uuid():
    return str(uuid.uuid4())


def _tool_random_number(minimum=0, maximum=100):
    if minimum > maximum:
        raise ValueError("minimum must be <= maximum")
    return random.randint(minimum, maximum)


def _tool_base64_encode(text):
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _tool_base64_decode(text):
    try:
        return base64.b64decode(text.encode("ascii")).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError) as e:
        raise ValueError(f"invalid base64 input: {e}")


def _tool_hash_text(text, algorithm="sha256"):
    if algorithm not in hashlib.algorithms_available:
        raise ValueError(f"unsupported algorithm: {algorithm}")
    return hashlib.new(algorithm, text.encode("utf-8")).hexdigest()


def _tool_http_get(url, timeout=10, max_bytes=4096):
    if not url.startswith(("http://", "https://")):
        raise ValueError("only http/https URLs are supported")
    req = urllib.request.Request(url, headers={"user-agent": "myagent-mcp-server/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read(max_bytes).decode("utf-8", errors="replace")
        return {"status": resp.status, "content_type": resp.headers.get("content-type", ""), "body": body}


def _tool_send_email(to, subject, body):
    host = os.environ.get("SMTP_HOST")
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ.get("SMTP_USER")
    password = os.environ.get("SMTP_PASSWORD")
    sender = os.environ.get("SMTP_FROM") or user

    if not host or not user or not sender:
        raise RuntimeError("send_email requires SMTP_HOST, SMTP_USER, SMTP_PASSWORD and SMTP_FROM")

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to

    with smtplib.SMTP(host, port, timeout=30) as server:
        server.starttls()
        server.login(user, password)
        server.sendmail(sender, [to], msg.as_string())

    return f"email sent to {to}"


def register_default_tools(server):
    server.register_tool(
        _tool_echo,
        name="echo",
        description="Echo a message back to the caller.",
        input_schema={
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
    )
    server.register_tool(
        _tool_current_time,
        name="current_time",
        description="Return the current time as a unix timestamp and ISO-8601 string.",
        input_schema={"type": "object", "properties": {}, "required": []},
    )
    server.register_tool(
        _tool_generate_uuid,
        name="generate_uuid",
        description="Generate a random UUID4 string.",
        input_schema={"type": "object", "properties": {}, "required": []},
    )
    server.register_tool(
        _tool_random_number,
        name="random_number",
        description="Generate a random integer between minimum and maximum (inclusive).",
        input_schema={
            "type": "object",
            "properties": {
                "minimum": {"type": "integer"},
                "maximum": {"type": "integer"},
            },
            "required": [],
        },
    )
    server.register_tool(
        _tool_base64_encode,
        name="base64_encode",
        description="Base64-encode UTF-8 text.",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    server.register_tool(
        _tool_base64_decode,
        name="base64_decode",
        description="Base64-decode a string back to UTF-8 text.",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    server.register_tool(
        _tool_hash_text,
        name="hash_text",
        description="Hash text with a hashlib algorithm (default sha256).",
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "algorithm": {"type": "string"},
            },
            "required": ["text"],
        },
    )
    server.register_tool(
        _tool_http_get,
        name="http_get",
        description="Fetch a URL over http/https and return status, content type and up to max_bytes of body text.",
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "timeout": {"type": "number"},
                "max_bytes": {"type": "integer"},
            },
            "required": ["url"],
        },
    )
    server.register_tool(
        _tool_send_email,
        name="send_email",
        description=(
            "Send an email via SMTP. Requires SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD "
            "and SMTP_FROM environment variables to be configured."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    )

    return server


def load_extra_tools(server, module_names=None):
    if module_names is None:
        env = os.environ.get("MCP_EXTRA_TOOLS", "")
        module_names = [m.strip() for m in env.split(",") if m.strip()]

    loaded = []
    for module_name in module_names:
        module = importlib.import_module(module_name)
        register = getattr(module, "register_tools", None)
        if register is None:
            raise RuntimeError(f"{module_name} has no register_tools(server) function")
        register(server)
        loaded.append(module_name)

    return loaded


def build_server(name="myagent-mcp-server", version="0.1", default_tools=True, extra_tools=True):
    server = MCPServer(name=name, version=version)
    if default_tools:
        register_default_tools(server)
    if extra_tools:
        load_extra_tools(server)
    return server


def main():
    server = build_server()
    server.serve()


if __name__ == "__main__":
    main()
