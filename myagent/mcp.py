import itertools
import json
import subprocess
import threading

from .tool_base import Tool


class MCPClient:
    def __init__(self, command, env=None):
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def _call(self, method, params=None):
        req_id = next(self._ids)
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        with self._lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            resp = None
            while resp is None:
                line = self.proc.stdout.readline()
                if not line:
                    err = self.proc.stderr.read()
                    raise RuntimeError(f"MCP server closed the connection: {err[:500]}")
                try:
                    candidate = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if candidate.get("id") == req_id:
                    resp = candidate
        if "error" in resp:
            raise RuntimeError(f"MCP error: {resp['error']}")
        return resp.get("result")

    def _notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        with self._lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()

    def initialize(self):
        result = self._call("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "myagent", "version": "0.1"},
        })
        self._notify("notifications/initialized")
        return result

    def list_tools(self):
        result = self._call("tools/list")
        return result.get("tools", [])

    def call_tool(self, name, arguments):
        return self._call("tools/call", {"name": name, "arguments": arguments})

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class MCPToolAdapter(Tool):
    def __init__(self, client, tool_spec):
        self.client = client
        self.name = tool_spec["name"]
        self.description = tool_spec.get("description", "")
        self.input_schema = tool_spec.get("inputSchema") or {"type": "object", "properties": {}, "required": []}

    def execute(self, **kwargs):
        return self.client.call_tool(self.name, kwargs)


def load_mcp_tools(command, env=None):
    client = MCPClient(command, env=env)
    client.initialize()
    specs = client.list_tools()
    return client, [MCPToolAdapter(client, spec) for spec in specs]
