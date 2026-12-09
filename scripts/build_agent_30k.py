import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import json_repair

from gptmodel.serving.protocols import _tools_system_block, normalize_tool_specs
from gptmodel.tokenization.control_tokens import DEFAULT_CONTROL_TOKENS

_TOOL_BLOCK_RE = re.compile(
    r"<(tool_call|toolcall|function_call|functioncall)\b[^>]*>\s*(.*?)\s*</\1>",
    flags=re.DOTALL | re.IGNORECASE,
)
_TOOLS_SPEC_RE = re.compile(
    r"<tools>\s*(.*?)\s*</tools>",
    flags=re.DOTALL | re.IGNORECASE,
)
_TOOL_RESP_RE = re.compile(
    r"</?(?:tool_response|\|tool_response\|)\b[^>]*>",
    flags=re.IGNORECASE,
)
_THINK_RE = re.compile(
    r"<(?:think|\|think\||thought|reasoning)\b[^>]*>(.*?)</(?:think|\|think\||thought|reasoning)>",
    flags=re.DOTALL | re.IGNORECASE,
)

HF_SOURCES = [
    {
        "name": "nemotron_opencode",
        "repo": "nvidia/Nemotron-SFT-OpenCode-v1",
        "config": None,
        "split": "train",
        "ratio": 0.35,
    },
    {
        "name": "swe_smith",
        "repo": "SWE-bench/SWE-smith-trajectories",
        "config": None,
        "split": "tool",
        "fallback_splits": ["train", "xml"],
        "ratio": 0.15,
    },
    {
        "name": "xlam_60k",
        "repo": "Salesforce/xlam-function-calling-60k",
        "config": None,
        "split": "train",
        "ratio": 0.15,
    },
    {
        "name": "hermes_fc",
        "repo": "NousResearch/hermes-function-calling-v1",
        "config": "func_calling",
        "fallback_configs": [None, "func_calling_singleturn"],
        "split": "train",
        "ratio": 0.10,
    },
    {
        "name": "opencode_reasoning_2",
        "repo": "nvidia/OpenCodeReasoning-2",
        "config": None,
        "split": "python",
        "fallback_splits": ["train", "cpp"],
        "ratio": 0.15,
    },
]

CLAUDE_CODE_TOOLS = [
    {
        "name": "Bash",
        "description": "Execute a shell command in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "Read",
        "description": "Read a file from the local filesystem.",
        "parameters": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
        },
    },
    {
        "name": "Write",
        "description": "Write full content to a file on disk.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "Edit",
        "description": "Replace an exact string in an existing file.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "Glob",
        "description": "Find files matching a glob pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "Grep",
        "description": "Search file contents with a regular expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "LS",
        "description": "List files and directories at a given path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "EnterPlanMode",
        "description": "Enter planning mode for large architectural redesigns only.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "AskUserQuestion",
        "description": "Ask the user a clarifying question when requirements are ambiguous.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
]

CODEX_TOOLS = [
    {
        "name": "shell",
        "description": "Run a shell command and return stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read text contents from a file path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a file with given text.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_dir",
        "description": "List entries inside a directory.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]

GEMINI_CLI_TOOLS = [
    {
        "name": "run_shell_command",
        "description": "Run a terminal command in the working directory.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file by absolute or relative path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write contents to a file path.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "glob",
        "description": "Match file paths by glob pattern.",
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
]


def _parse_json_maybe(val):
    if val is None:
        return None
    if isinstance(val, (dict, list)):
        return val
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        try:
            return json_repair.loads(s)
        except Exception:
            return None


def _flatten_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _format_tool_call(name, arguments):
    if not isinstance(name, str) or not name.strip():
        return None
    if isinstance(arguments, str):
        parsed = _parse_json_maybe(arguments)
        arguments = parsed if isinstance(parsed, dict) else {}
    if not isinstance(arguments, dict):
        arguments = {}
    payload = json.dumps({"name": name.strip(), "arguments": arguments}, ensure_ascii=False)
    return f"{DEFAULT_CONTROL_TOKENS.tool_call_start}\n{payload}\n{DEFAULT_CONTROL_TOKENS.tool_call_end}"


def _format_tool_response(content, call_id="call_1", max_chars=2400):
    text = _TOOL_RESP_RE.sub("", _flatten_content(content)).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"
    payload = json.dumps({"tool_call_id": str(call_id or "call_1"), "content": text}, ensure_ascii=False)
    return f"{DEFAULT_CONTROL_TOKENS.tool_response_start}\n{payload}\n{DEFAULT_CONTROL_TOKENS.tool_response_end}"


def _extract_structured_tool_calls(raw_calls):
    out = []
    if not raw_calls:
        return out
    if isinstance(raw_calls, str):
        raw_calls = _parse_json_maybe(raw_calls)
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        return out
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        if isinstance(tc.get("function"), dict):
            name = tc["function"].get("name")
            args = tc["function"].get("arguments", {})
        else:
            name = tc.get("name") or tc.get("tool")
            args = tc.get("arguments", tc.get("input", tc.get("parameters", {})))
        formatted = _format_tool_call(name, args)
        if formatted:
            out.append(formatted)
    return out


def _normalize_assistant_text(text, tool_calls=None, reasoning=None, think_open="<think>", think_close="</think>"):
    text = _flatten_content(text).strip()
    think_chunks = []
    if isinstance(reasoning, str) and reasoning.strip():
        think_chunks.append(reasoning.strip())

    def _collect_think(match):
        inner = (match.group(1) or "").strip()
        if inner:
            think_chunks.append(inner)
        return ""

    text = _THINK_RE.sub(_collect_think, text).strip()

    extracted_calls = []

    def _collect_tool(match):
        parsed = _parse_json_maybe(match.group(2))
        if isinstance(parsed, dict):
            formatted = _format_tool_call(
                parsed.get("name") or parsed.get("tool"),
                parsed.get("arguments", parsed.get("parameters", parsed.get("input", {}))),
            )
            if formatted:
                extracted_calls.append(formatted)
                return ""
        elif isinstance(parsed, list):
            ok = False
            for item in parsed:
                if isinstance(item, dict):
                    formatted = _format_tool_call(
                        item.get("name") or item.get("tool"),
                        item.get("arguments", item.get("parameters", item.get("input", {}))),
                    )
                    if formatted:
                        extracted_calls.append(formatted)
                        ok = True
            if ok:
                return ""
        return match.group(0)

    text = _TOOL_BLOCK_RE.sub(_collect_tool, text).strip()
    extracted_calls.extend(_extract_structured_tool_calls(tool_calls))

    if "<tool_call" in text.lower() or "<function_call" in text.lower():
        return None

    parts = []
    if think_chunks:
        joined_think = "\n".join(think_chunks).strip()
        if joined_think:
            parts.append(f"{think_open}\n{joined_think}\n{think_close}")
    if text:
        parts.append(text)
    if extracted_calls:
        parts.append("\n".join(extracted_calls))
    combined = "\n".join(p for p in parts if p).strip()
    return combined or None


def _extract_tools_from_system(sys_text):
    if not sys_text or "<tools>" not in sys_text.lower():
        return sys_text, []
    found_specs = []

    def _strip_tools(match):
        raw = (match.group(1) or "").strip()
        parsed = _parse_json_maybe(raw)
        if isinstance(parsed, list):
            found_specs.extend(parsed)
            return ""
        if isinstance(parsed, dict):
            found_specs.append(parsed)
            return ""
        for line in raw.splitlines():
            obj = _parse_json_maybe(line)
            if isinstance(obj, dict):
                found_specs.append(obj)
        return "" if found_specs else match.group(0)

    cleaned = _TOOLS_SPEC_RE.sub(_strip_tools, sys_text).strip()
    return cleaned, found_specs


def _map_role(raw_role):
    r = str(raw_role or "").strip().lower()
    if r in ("system", "developer"):
        return "system"
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "gpt", "model", "bot"):
        return "assistant"
    if r in ("tool", "function", "observation", "tool_response"):
        return "tool"
    return None


def normalize_conversation(raw_messages, tools=None, think_open="<think>", think_close="</think>"):
    if isinstance(raw_messages, str):
        raw_messages = _parse_json_maybe(raw_messages)
    if not isinstance(raw_messages, list) or not raw_messages:
        return None

    sys_parts = []
    extracted_tools = list(tools) if isinstance(tools, list) else []
    body = []
    call_counter = 0

    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = _map_role(item.get("role") or item.get("from"))
        if role is None:
            continue
        raw_content = item.get("content") if "content" in item else item.get("value")

        if role == "system":
            cleaned_sys, inline_tools = _extract_tools_from_system(_flatten_content(raw_content))
            if inline_tools:
                extracted_tools.extend(inline_tools)
            if cleaned_sys:
                sys_parts.append(cleaned_sys)
            continue

        if role == "user":
            txt = _flatten_content(raw_content).strip()
            if not txt:
                continue
            if body and body[-1]["role"] == "user":
                body[-1]["content"] = body[-1]["content"] + "\n" + txt
            else:
                body.append({"role": "user", "content": txt})
            continue

        if role == "assistant":
            reasoning = item.get("reasoning_content") or item.get("reasoning") or item.get("thought")
            norm = _normalize_assistant_text(
                raw_content,
                tool_calls=item.get("tool_calls") or item.get("function_call"),
                reasoning=reasoning,
                think_open=think_open,
                think_close=think_close,
            )
            if not norm:
                return None
            if body and body[-1]["role"] == "assistant":
                body[-1]["content"] = body[-1]["content"] + "\n" + norm
            else:
                body.append({"role": "assistant", "content": norm})
            continue

        if role == "tool":
            call_counter += 1
            cid = item.get("tool_call_id") or item.get("id") or f"call_{call_counter}"
            body.append({"role": "tool", "content": _format_tool_response(raw_content, call_id=cid)})

    if not body:
        return None
    while body and body[0]["role"] != "user":
        body.pop(0)
    while body and body[-1]["role"] != "assistant":
        body.pop()
    if len(body) < 2:
        return None
    has_user = any(m["role"] == "user" for m in body)
    has_assistant = any(m["role"] == "assistant" for m in body)
    if not (has_user and has_assistant):
        return None

    tool_block = _tools_system_block(normalize_tool_specs(extracted_tools)) if extracted_tools else ""
    sys_text = "\n\n".join(p for p in ["\n".join(sys_parts).strip(), tool_block] if p).strip()
    if sys_text:
        return [{"role": "system", "content": sys_text}] + body
    return body


def convert_nemotron_opencode(row, think_open="<think>", think_close="</think>"):
    msgs = row.get("messages") or row.get("conversations")
    tools = _parse_json_maybe(row.get("tools"))
    return normalize_conversation(msgs, tools=tools, think_open=think_open, think_close=think_close)


def convert_swe_smith(row, think_open="<think>", think_close="</think>"):
    resolved = row.get("resolved")
    if resolved is False:
        return None
    msgs = row.get("messages") or row.get("trajectory") or row.get("conversations")
    tools = _parse_json_maybe(row.get("tools"))
    return normalize_conversation(msgs, tools=tools, think_open=think_open, think_close=think_close)


def convert_xlam(row, think_open="<think>", think_close="</think>"):
    query = _flatten_content(row.get("query")).strip()
    if not query:
        return None
    tools = _parse_json_maybe(row.get("tools"))
    answers = _parse_json_maybe(row.get("answers"))
    if not isinstance(tools, list) or not tools:
        return None
    calls = _extract_structured_tool_calls(answers)
    if not calls:
        return None
    sys_block = _tools_system_block(normalize_tool_specs(tools))
    if not sys_block:
        return None
    return [
        {"role": "system", "content": f"You are a helpful coding and tool-use assistant.\n\n{sys_block}"},
        {"role": "user", "content": query},
        {"role": "assistant", "content": "\n".join(calls)},
    ]


def convert_hermes(row, think_open="<think>", think_close="</think>"):
    convs = row.get("conversations") or row.get("messages")
    tools = _parse_json_maybe(row.get("tools"))
    return normalize_conversation(convs, tools=tools, think_open=think_open, think_close=think_close)


def convert_opencode_reasoning(row, think_open="<think>", think_close="</think>"):
    q = _flatten_content(row.get("question") or row.get("input") or row.get("prompt")).strip()
    if not q:
        return None
    solution = _flatten_content(row.get("solution") or row.get("output") or row.get("answer")).strip()
    r1 = _flatten_content(row.get("r1_generation") or row.get("reasoning") or "").strip()
    if not solution and not r1:
        return None
    if r1 and not solution:
        assistant_txt = _normalize_assistant_text(r1, think_open=think_open, think_close=think_close)
    elif r1:
        clean_r1 = _THINK_RE.sub(lambda m: (m.group(1) or "").strip(), r1).strip()
        if len(clean_r1) > 2200:
            clean_r1 = clean_r1[:2200].rstrip()
        assistant_txt = f"{think_open}\n{clean_r1}\n{think_close}\n{solution}"
    else:
        assistant_txt = solution
    if not assistant_txt:
        return None
    return [
        {"role": "system", "content": "You are an expert software engineer. Solve coding tasks accurately and concisely."},
        {"role": "user", "content": q},
        {"role": "assistant", "content": assistant_txt},
    ]


CONVERTERS = {
    "nemotron_opencode": convert_nemotron_opencode,
    "swe_smith": convert_swe_smith,
    "xlam_60k": convert_xlam,
    "hermes_fc": convert_hermes,
    "opencode_reasoning_2": convert_opencode_reasoning,
}


def generate_calibration_samples(target_n, seed=42, think_open="<think>", think_close="</think>"):
    rng = random.Random(seed)
    claude_sys = "You are a helpful coding assistant.\n\n" + _tools_system_block(CLAUDE_CODE_TOOLS)
    codex_sys = "You are a helpful coding assistant.\n\n" + _tools_system_block(CODEX_TOOLS)
    gemini_sys = "You are a helpful coding assistant.\n\n" + _tools_system_block(GEMINI_CLI_TOOLS)

    desktop_dirs = [
        ("C:\\Users\\Ali\\Desktop", "notes.txt\nproject_a/\nresume.pdf\nscripts/"),
        ("C:\\Users\\Dev\\Desktop", "app.py\nbuild/\nREADME.md\ntodos.json"),
        ("~/Desktop", "data/\ndemo.py\nreport.md\nworkspace/"),
        ("Desktop", "api/\nconfig.yaml\nnotes.md\nrun.ps1"),
    ]
    api_frameworks = [
        ("flask", "app.py", "from flask import Flask, jsonify\n\napp = Flask(__name__)\n\n@app.route('/')\ndef hello():\n    return jsonify({'message': 'Hello, World!'})\n\nif __name__ == '__main__':\n    app.run(port=5000)\n", "py -c \"from app import app; c = app.test_client(); r = c.get('/'); assert r.status_code == 200; print(r.get_json())\"", "{'message': 'Hello, World!'}"),
        ("fastapi", "main.py", "from fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get('/')\ndef hello():\n    return {'message': 'Hello, World!'}\n", "py -c \"from fastapi.testclient import TestClient; from main import app; r = TestClient(app).get('/'); assert r.status_code == 200; print(r.json())\"", "{'message': 'Hello, World!'}"),
        ("http.server", "server.py", "from http.server import BaseHTTPRequestHandler, HTTPServer\nimport json\n\nclass Handler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        self.send_response(200)\n        self.send_header('Content-Type', 'application/json')\n        self.end_headers()\n        self.wfile.write(json.dumps({'message': 'Hello, World!'}).encode())\n", "py -m py_compile server.py && echo OK", "OK"),
    ]
    abstention_pairs = [
        ("How do I list all directories on my Desktop in PowerShell?", "Run `Get-ChildItem -Path \"$HOME\\Desktop\" -Directory` in PowerShell."),
        ("How do I list files in a folder using Python?", "Use `os.listdir(path)` or `[p.name for p in pathlib.Path(path).iterdir()]`."),
        ("What is the difference between a list and a tuple in Python?", "A `list` is mutable (can be modified in place), while a `tuple` is immutable and hashable when its elements are hashable."),
        ("How do I create a virtual environment on Windows with py?", "Run `py -m venv .venv` and activate it with `.venv\\Scripts\\Activate.ps1`."),
        ("hi", "Hello! How can I help you with your code or workspace today?"),
        ("hello, what can you do?", "I can inspect files, edit code, run shell commands and tests, and answer programming questions."),
        ("Explain what HTTP 404 means.", "HTTP 404 Not Found means the server could not find the requested resource at that URL."),
        ("How do I check git status and current branch?", "Run `git status` to inspect modified files and `git branch --show-current` to see the active branch."),
        ("How do I write a hello world Flask route?", "Create an `app = Flask(__name__)`, decorate a function with `@app.route('/')`, and return `'Hello, World!'`."),
        ("What does Exit code 49 mean for python on Windows?", "Windows opened the Microsoft Store python execution alias because `python` is not on PATH. Use `py` instead or disable the alias in App execution aliases."),
    ]
    bugfix_cases = [
        ("utils.py", "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n", "py -m unittest tests/test_utils.py", "Ran 3 tests in 0.004s\nOK", "Fixed `add` in `utils.py` to return `a + b` and verified all 3 unit tests pass."),
        ("math_ops.py", "def divide(a, b):\n    return a / b\n", "def divide(a, b):\n    if b == 0:\n        raise ValueError('division by zero')\n    return a / b\n", "py -m unittest tests/test_math_ops.py", "Ran 4 tests in 0.005s\nOK", "Added a zero-denominator guard in `math_ops.py` and verified all 4 tests pass."),
        ("config.py", "DEFAULT_PORT = 800\n", "DEFAULT_PORT = 8000\n", "py -c \"import config; assert config.DEFAULT_PORT == 8000; print('OK')\"", "OK", "Updated `DEFAULT_PORT` in `config.py` from `800` to `8000` and verified it."),
        ("parser.py", "def parse_csv_line(line):\n    return line.split(';')\n", "def parse_csv_line(line):\n    return [part.strip() for part in line.split(',')]\n", "py -m unittest tests/test_parser.py", "Ran 5 tests in 0.006s\nOK", "Updated `parse_csv_line` in `parser.py` to split on commas and strip whitespace; all 5 tests pass."),
    ]

    samples = []
    i = 0
    while len(samples) < target_n:
        mode = i % 6
        i += 1

        if mode == 0:
            path, listing = rng.choice(desktop_dirs)
            prompt = rng.choice([
                f"List files and directories in {path}",
                f"Show me all files and folders in {path}",
                f"List all directories in {path}",
            ])
            use_reminder = (i % 2 == 0)
            if use_reminder:
                prompt = "<system-reminder>\nThe following skills are available for use with the Skill tool: docx, pdf, pptx, xlsx.\n</system-reminder>\n" + prompt
            harness = rng.choice(["claude", "codex", "gemini"])
            if harness == "claude":
                sys_m = claude_sys
                tc = _format_tool_call("LS", {"path": path}) if rng.random() < 0.5 else _format_tool_call("Bash", {"command": f'dir "{path}"'})
            elif harness == "codex":
                sys_m = codex_sys
                tc = _format_tool_call("list_dir", {"path": path})
            else:
                sys_m = gemini_sys
                tc = _format_tool_call("run_shell_command", {"command": f'dir "{path}"'})
            samples.append([
                {"role": "system", "content": sys_m},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"{think_open}\nThe user wants to inspect the entries in {path}. I will call the tool directly.\n{think_close}\n{tc}"},
                {"role": "tool", "content": _format_tool_response(listing, call_id="call_1")},
                {"role": "assistant", "content": f"Entries in `{path}`:\n```\n{listing}\n```"},
            ])

        elif mode == 1:
            fw, fname, code, test_cmd, test_out = rng.choice(api_frameworks)
            prompt = rng.choice([
                f"Write hello world api in python {fw} and test and run that",
                f"Create a minimal {fw} hello world API in {fname} and test it",
                f"Build and test a Python {fw} hello world endpoint",
            ])
            harness = rng.choice(["claude", "codex", "gemini"])
            if harness == "claude":
                sys_m = claude_sys
                tc_write = _format_tool_call("Write", {"file_path": fname, "content": code})
                tc_run = _format_tool_call("Bash", {"command": test_cmd})
            elif harness == "codex":
                sys_m = codex_sys
                tc_write = _format_tool_call("write_file", {"path": fname, "content": code})
                tc_run = _format_tool_call("shell", {"command": test_cmd})
            else:
                sys_m = gemini_sys
                tc_write = _format_tool_call("write_file", {"path": fname, "content": code})
                tc_run = _format_tool_call("run_shell_command", {"command": test_cmd})
            samples.append([
                {"role": "system", "content": sys_m},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"{think_open}\nThis is a direct implementation and test request. I should write `{fname}` directly without entering plan mode.\n{think_close}\n{tc_write}"},
                {"role": "tool", "content": _format_tool_response(f"Wrote {fname} ({len(code)} bytes).", call_id="call_1")},
                {"role": "assistant", "content": f"{think_open}\nNow run a quick smoke test to verify the endpoint.\n{think_close}\n{tc_run}"},
                {"role": "tool", "content": _format_tool_response(test_out, call_id="call_2")},
                {"role": "assistant", "content": f"Created `{fname}` with a {fw} hello-world endpoint and verified it returns `{test_out}`."},
            ])

        elif mode == 2:
            fw, fname, code, test_cmd, test_out = rng.choice(api_frameworks)
            tc1 = _format_tool_call("Bash", {"command": "python --version"})
            tc2 = _format_tool_call("Bash", {"command": "py --version"})
            tc3 = _format_tool_call("Write", {"file_path": fname, "content": code})
            tc4 = _format_tool_call("Bash", {"command": test_cmd})
            samples.append([
                {"role": "system", "content": claude_sys},
                {"role": "user", "content": f"Check python version, then write and test a {fw} hello world API in {fname}"},
                {"role": "assistant", "content": tc1},
                {"role": "tool", "content": _format_tool_response("Exit code 49: Python was not found; run without arguments to install from the Microsoft Store.", call_id="call_1")},
                {"role": "user", "content": "use py"},
                {"role": "assistant", "content": f"{think_open}\nThe user told me to use `py` instead of `python`. I will switch to `py` immediately.\n{think_close}\n{tc2}"},
                {"role": "tool", "content": _format_tool_response("Python 3.12.4", call_id="call_2")},
                {"role": "assistant", "content": tc3},
                {"role": "tool", "content": _format_tool_response(f"Wrote {fname}.", call_id="call_3")},
                {"role": "assistant", "content": tc4},
                {"role": "tool", "content": _format_tool_response(test_out, call_id="call_4")},
                {"role": "assistant", "content": f"Verified `py` (Python 3.12.4), wrote `{fname}`, and tested it successfully (`{test_out}`)."},
            ])

        elif mode == 3:
            q, a = rng.choice(abstention_pairs)
            sys_m = rng.choice([claude_sys, codex_sys, gemini_sys])
            samples.append([
                {"role": "system", "content": sys_m},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ])

        elif mode == 4:
            fname, old_s, new_s, cmd, out, summary = rng.choice(bugfix_cases)
            tc_read = _format_tool_call("Read", {"file_path": fname})
            tc_edit = _format_tool_call("Edit", {"file_path": fname, "old_string": old_s, "new_string": new_s})
            tc_test = _format_tool_call("Bash", {"command": cmd})
            samples.append([
                {"role": "system", "content": claude_sys},
                {"role": "user", "content": f"Inspect `{fname}`, fix the bug, and run the tests."},
                {"role": "assistant", "content": f"{think_open}\nLet me read `{fname}` first to locate the bug.\n{think_close}\n{tc_read}"},
                {"role": "tool", "content": _format_tool_response(old_s, call_id="call_1")},
                {"role": "assistant", "content": f"{think_open}\nI see the issue in `{fname}`. Applying the fix with Edit.\n{think_close}\n{tc_edit}"},
                {"role": "tool", "content": _format_tool_response(f"Updated {fname}.", call_id="call_2")},
                {"role": "assistant", "content": tc_test},
                {"role": "tool", "content": _format_tool_response(out, call_id="call_3")},
                {"role": "assistant", "content": summary},
            ])

        else:
            pattern = rng.choice(["TODO", "def train", "FastAPI", "class GPT"])
            hit_file = rng.choice(["src/app.py", "src/trainer.py", "src/server.py", "src/model.py"])
            tc_grep = _format_tool_call("Grep", {"pattern": pattern, "path": "src"})
            tc_read = _format_tool_call("Read", {"file_path": hit_file})
            samples.append([
                {"role": "system", "content": claude_sys},
                {"role": "user", "content": f"Find where `{pattern}` is defined under `src` and inspect that file."},
                {"role": "assistant", "content": tc_grep},
                {"role": "tool", "content": _format_tool_response(f"{hit_file}:12:{pattern}", call_id="call_1")},
                {"role": "assistant", "content": tc_read},
                {"role": "tool", "content": _format_tool_response(f"# {hit_file}\n{pattern} ...", call_id="call_2")},
                {"role": "assistant", "content": f"Found `{pattern}` at `{hit_file}:12` and confirmed its definition in `{hit_file}`."},
            ])

    return samples[:target_n]


def estimate_token_length(messages, tokenizer=None):
    if tokenizer is not None:
        return len(tokenizer.format_messages(messages, add_generation_prompt=False))
    total_chars = sum(len(m.get("content") or "") + len(m.get("role") or "") + 8 for m in messages)
    return max(1, total_chars // 4 + len(messages) * 4)


def _sample_fingerprint(messages):
    h = hashlib.sha1()
    for m in messages:
        if m.get("role") in ("user", "assistant"):
            h.update(m["role"].encode("utf-8"))
            h.update(b":")
            h.update((m.get("content") or "").strip().encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def _iter_hf_source(spec, hf_token=None):
    from datasets import load_dataset

    configs = [spec.get("config")] + list(spec.get("fallback_configs") or [])
    splits = [spec.get("split", "train")] + list(spec.get("fallback_splits") or [])
    last_err = None
    for cfg in configs:
        for spl in splits:
            try:
                kwargs = {"split": spl, "streaming": True}
                if hf_token:
                    kwargs["token"] = hf_token
                if cfg is not None:
                    ds = load_dataset(spec["repo"], cfg, **kwargs)
                else:
                    ds = load_dataset(spec["repo"], **kwargs)
                return iter(ds)
            except Exception as exc:
                last_err = exc
    raise RuntimeError(f"Failed loading {spec['repo']}: {last_err}")


def collect_from_iterable(
    source_name,
    iterable,
    target_n,
    max_seq_len,
    tokenizer=None,
    seen=None,
    think_open="<think>",
    think_close="</think>",
    max_scan_multiplier=8,
):
    converter = CONVERTERS[source_name]
    if seen is None:
        seen = set()
    kept = []
    scanned = 0
    dropped_len = 0
    dropped_invalid = 0
    max_scan = max(target_n * max_scan_multiplier, 2000)

    for row in iterable:
        if len(kept) >= target_n or scanned >= max_scan:
            break
        scanned += 1
        try:
            msgs = converter(row, think_open=think_open, think_close=think_close)
        except Exception:
            dropped_invalid += 1
            continue
        if not msgs:
            dropped_invalid += 1
            continue
        tok_len = estimate_token_length(msgs, tokenizer=tokenizer)
        if tok_len < 16 or tok_len > max_seq_len:
            dropped_len += 1
            continue
        fp = _sample_fingerprint(msgs)
        if fp in seen:
            continue
        seen.add(fp)
        kept.append({"source": source_name, "messages": msgs})

    return kept, {
        "source": source_name,
        "target": target_n,
        "kept": len(kept),
        "scanned": scanned,
        "dropped_len": dropped_len,
        "dropped_invalid": dropped_invalid,
    }


def build_dataset(
    out_dir,
    total=30000,
    val_ratio=0.05,
    max_seq_len=2048,
    tokenizer_path=None,
    seed=42,
    offline=False,
    hf_token=None,
    think_style="qwen3",
    custom_iterables=None,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = None
    if tokenizer_path:
        from gptmodel.tokenization.tokenizer import QwenTokenizer

        tokenizer = QwenTokenizer.load(tokenizer_path)

    if think_style == "atomic":
        think_open = DEFAULT_CONTROL_TOKENS.think_start
        think_close = DEFAULT_CONTROL_TOKENS.think_end
    else:
        think_open = "<think>"
        think_close = "</think>"

    seen = set()
    all_rows = []
    stats = []
    available_sources = []

    hf_budget_total = int(round(total * 0.90))
    cal_target = max(1, total - hf_budget_total)

    if not offline:
        for spec in HF_SOURCES:
            name = spec["name"]
            target_n = max(1, int(round(total * spec["ratio"])))
            try:
                if custom_iterables is not None and name in custom_iterables:
                    it = iter(custom_iterables[name])
                else:
                    it = _iter_hf_source(spec, hf_token=hf_token)
                rows, st = collect_from_iterable(
                    name,
                    it,
                    target_n=target_n,
                    max_seq_len=max_seq_len,
                    tokenizer=tokenizer,
                    seen=seen,
                    think_open=think_open,
                    think_close=think_close,
                )
                all_rows.extend(rows)
                stats.append(st)
                available_sources.append((spec, it))
                print(
                    f"[build_agent_30k] {name}: kept {st['kept']}/{target_n} "
                    f"(scanned={st['scanned']}, dropped_len={st['dropped_len']}, invalid={st['dropped_invalid']})",
                    flush=True,
                )
            except Exception as exc:
                stats.append({"source": name, "target": target_n, "kept": 0, "error": str(exc)})
                print(f"[build_agent_30k] warning: skipped {name}: {exc}", flush=True)

        shortfall = hf_budget_total - len(all_rows)
        if shortfall > 0 and available_sources:
            per_src = max(1, (shortfall + len(available_sources) - 1) // len(available_sources))
            for spec, it in available_sources:
                if shortfall <= 0:
                    break
                take = min(per_src, shortfall)
                extra_rows, extra_st = collect_from_iterable(
                    spec["name"],
                    it,
                    target_n=take,
                    max_seq_len=max_seq_len,
                    tokenizer=tokenizer,
                    seen=seen,
                    think_open=think_open,
                    think_close=think_close,
                )
                all_rows.extend(extra_rows)
                shortfall -= len(extra_rows)
                stats.append({"source": f"{spec['name']}_backfill", "kept": len(extra_rows), "target": take})

    remaining = max(cal_target, total - len(all_rows))
    cal_raw = generate_calibration_samples(remaining * 3, seed=seed, think_open=think_open, think_close=think_close)
    cal_kept = []
    for msgs in cal_raw:
        if len(cal_kept) >= remaining:
            break
        if estimate_token_length(msgs, tokenizer=tokenizer) <= max_seq_len:
            cal_kept.append({"source": "calibration_local", "messages": msgs})
    all_rows.extend(cal_kept)
    stats.append({"source": "calibration_local", "target": remaining, "kept": len(cal_kept)})

    rng = random.Random(seed)
    rng.shuffle(all_rows)
    if len(all_rows) > total:
        all_rows = all_rows[:total]

    val_n = max(1, int(round(len(all_rows) * val_ratio))) if len(all_rows) > 1 else 0
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    train_path = out_path / "train.jsonl"
    val_path = out_path / "val.jsonl"
    manifest_path = out_path / "manifest.json"

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "total": len(all_rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "max_seq_len": max_seq_len,
        "think_style": think_style,
        "offline": bool(offline),
        "seed": seed,
        "sources": stats,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(
        f"[build_agent_30k] done: train={len(train_rows)} val={len(val_rows)} -> {out_path}",
        flush=True,
    )
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/agent_30k")
    p.add_argument("--total", type=int, default=30000)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--think-style", choices=["qwen3", "atomic"], default="qwen3")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    build_dataset(
        out_dir=args.out_dir,
        total=args.total,
        val_ratio=args.val_ratio,
        max_seq_len=args.max_seq_len,
        tokenizer_path=args.tokenizer,
        seed=args.seed,
        offline=args.offline,
        hf_token=args.hf_token,
        think_style=args.think_style,
    )


if __name__ == "__main__":
    main()
