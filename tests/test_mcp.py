import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.mcp import load_mcp_tools
from myagent.mcp_server import MCPServer, build_server, register_default_tools


def test_server_handles_initialize_and_lists_tools():
    server = build_server()

    resp = server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
    })
    assert resp["id"] == 1
    assert resp["result"]["serverInfo"]["name"] == "myagent-mcp-server"
    assert resp["result"]["capabilities"]["tools"] == {}

    resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in resp["result"]["tools"]]
    assert "echo" in names
    assert "send_email" in names
    assert "hash_text" in names

    echo_spec = next(t for t in resp["result"]["tools"] if t["name"] == "echo")
    assert "message" in echo_spec["inputSchema"]["properties"]
    assert echo_spec["inputSchema"]["required"] == ["message"]


def test_server_calls_tools_in_process():
    server = build_server()

    resp = server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "echo", "arguments": {"message": "hello"}},
    })
    assert resp["result"]["content"][0]["text"] == "hello"
    assert resp["result"]["isError"] is False

    resp = server.handle_request({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "hash_text", "arguments": {"text": "abc", "algorithm": "sha256"}},
    })
    import hashlib
    assert resp["result"]["content"][0]["text"] == hashlib.sha256(b"abc").hexdigest()


def test_server_reports_tool_errors_as_iserror():
    server = build_server()

    resp = server.handle_request({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "no_such_tool", "arguments": {}},
    })
    assert resp["result"]["isError"] is True
    assert "unknown tool" in resp["result"]["content"][0]["text"]

    resp = server.handle_request({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "base64_decode", "arguments": {"text": "!!not base64!!"}},
    })
    assert resp["result"]["isError"] is True

    resp = server.handle_request({"jsonrpc": "2.0", "id": 7, "method": "not/a/method"})
    assert "error" in resp
    assert resp["error"]["code"] == -32601


def test_server_custom_tool_registration():
    server = MCPServer()

    @server.tool(
        description="Add two integers.",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    def add(a, b):
        return a + b

    resp = server.handle_request({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "add", "arguments": {"a": 2, "b": 3}},
    })
    assert resp["result"]["content"][0]["text"] == "5"


def test_server_serve_loop_over_lines():
    import io
    import json

    server = register_default_tools(MCPServer())
    echo_call = '{"jsonrpc": "2.0", "id": 1, "method": "tools/call", '
    echo_call += '"params": {"name": "echo", "arguments": {"message": "hi"}}}\n'
    stdin = io.StringIO(
        echo_call
        + "not json at all\n"
        + '{"jsonrpc": "2.0", "method": "notifications/initialized"}\n'
    )
    stdout = io.StringIO()

    server.serve(stdin=stdin, stdout=stdout)

    lines = [json.loads(l) for l in stdout.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["result"]["content"][0]["text"] == "hi"
    assert lines[1]["error"]["code"] == -32700


def test_client_round_trip_against_own_server():
    project_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")

    client, tools = load_mcp_tools([sys.executable, "-m", "myagent.mcp_server"], env=env)
    try:
        assert len(tools) >= 8
        echo = next(t for t in tools if t.name == "echo")
        assert "message" in echo.input_schema["properties"]

        result = echo.execute(message="hello from myagent")
        text = result["content"][0]["text"]
        assert text == "hello from myagent"

        b64 = next(t for t in tools if t.name == "base64_encode")
        result = b64.execute(text="myagent")
        assert result["content"][0]["text"] == "bXlhZ2VudA=="
    finally:
        client.close()


if __name__ == "__main__":
    test_server_handles_initialize_and_lists_tools()
    test_server_calls_tools_in_process()
    test_server_reports_tool_errors_as_iserror()
    test_server_custom_tool_registration()
    test_server_serve_loop_over_lines()
    test_client_round_trip_against_own_server()
    print("all tests passed")
