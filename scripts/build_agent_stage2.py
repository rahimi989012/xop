import argparse
import difflib
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_agent_30k import (
    CLAUDE_CODE_TOOLS,
    CODEX_TOOLS,
    GEMINI_CLI_TOOLS,
    _extract_structured_tool_calls,
    _flatten_content,
    _format_tool_call,
    _format_tool_response,
    _parse_json_maybe,
    convert_nemotron_opencode,
    convert_swe_smith,
    convert_xlam,
    estimate_token_length,
    normalize_conversation,
)
from gptmodel.serving.protocols import _tools_system_block, normalize_tool_specs
from gptmodel.tokenization.control_tokens import DEFAULT_CONTROL_TOKENS

_GLAIVE_TURN_RE = re.compile(
    r"(USER|ASSISTANT|FUNCTION RESPONSE)\s*:\s*",
    flags=re.IGNORECASE,
)
_GLAIVE_FUNC_CALL_RE = re.compile(
    r"<functioncall>\s*(\{.*?\})(?:\s*</functioncall>)?",
    flags=re.DOTALL | re.IGNORECASE,
)
_GLAIVE_EOS_RE = re.compile(r"<\|endoftext\|>", flags=re.IGNORECASE)

STAGE2_HF_SOURCES = [
    {
        "name": "swe_smith",
        "repos": [
            {"repo": "SWE-bench/SWE-smith-trajectories", "config": None, "splits": ["tool", "train", "xml"]},
        ],
        "ratio": 0.30,
    },
    {
        "name": "swe_gym_openhands",
        "repos": [
            {"repo": "SWE-Gym/OpenHands-SFT-Trajectories", "config": None, "splits": ["train"]},
            {"repo": "SWE-Gym/OpenHands-Sampled-Trajectories", "config": None, "splits": ["train"]},
            {"repo": "nebius/SWE-rebench-openhands-trajectories", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.18,
    },
    {
        "name": "nemotron_terminal",
        "repos": [
            {"repo": "nvidia/Nemotron-Terminal-Corpus", "config": None, "splits": ["train"]},
            {"repo": "nvidia/Nemotron-Terminal-Synthetic-Tasks", "config": None, "splits": ["train"]},
            {"repo": "nvidia/Nemotron-SFT-Agentic-v2", "config": "tool_calling", "splits": ["train"]},
            {"repo": "nvidia/Nemotron-SFT-OpenCode-v1", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.18,
    },
    {
        "name": "xlam_60k",
        "repos": [
            {"repo": "Salesforce/xlam-function-calling-60k", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.07,
    },
    {
        "name": "glaive_fc_v2",
        "repos": [
            {"repo": "glaiveai/glaive-function-calling-v2", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.07,
    },
    {
        "name": "commitpackft",
        "repos": [
            {"repo": "bigcode/commitpackft", "config": "python", "splits": ["train"]},
            {"repo": "bigcode/commitpackft", "config": "typescript", "splits": ["train"]},
            {"repo": "bigcode/commitpackft", "config": "javascript", "splits": ["train"]},
        ],
        "ratio": 0.10,
    },
]


def _extract_json_objects(text):
    objs = []
    decoder = json.JSONDecoder()
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = max(end, brace + 1)
        except Exception:
            idx = brace + 1
    return objs


def convert_swe_gym_openhands(row, think_open="<think>", think_close="</think>"):
    resolved = row.get("resolved")
    if resolved is False:
        return None
    status = str(row.get("exit_status") or "").strip().lower()
    if status and status not in ("submitted", "resolved", "success", "completed", "ok"):
        return None
    msgs = row.get("messages") or row.get("trajectory") or row.get("conversations")
    tools = _parse_json_maybe(row.get("tools"))
    return normalize_conversation(msgs, tools=tools, think_open=think_open, think_close=think_close)


def convert_nemotron_terminal(row, think_open="<think>", think_close="</think>"):
    msgs = row.get("messages") or row.get("conversations") or row.get("trajectory")
    if msgs:
        tools = _parse_json_maybe(row.get("tools"))
        return normalize_conversation(msgs, tools=tools, think_open=think_open, think_close=think_close)

    instruction = _flatten_content(row.get("instruction") or row.get("prompt") or row.get("task")).strip()
    commands = row.get("commands") or row.get("steps")
    if not instruction or not commands:
        return None
    if isinstance(commands, str):
        commands = _parse_json_maybe(commands)
    if not isinstance(commands, list) or not commands:
        return None

    sys_msg = "You are a terminal coding agent.\n\n" + _tools_system_block([CLAUDE_CODE_TOOLS[0]])
    conv = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": instruction},
    ]
    call_idx = 0
    for step in commands[:10]:
        if isinstance(step, str):
            cmd = step.strip()
            out = ""
            thought = ""
        elif isinstance(step, dict):
            cmd = str(step.get("command") or step.get("cmd") or step.get("input") or "").strip()
            out = str(step.get("output") or step.get("stdout") or step.get("observation") or "").strip()
            thought = str(step.get("thought") or step.get("reasoning") or "").strip()
        else:
            continue
        if not cmd:
            continue
        call_idx += 1
        tc = _format_tool_call("Bash", {"command": cmd})
        if not tc:
            continue
        asst = f"{think_open}\n{thought}\n{think_close}\n{tc}" if thought else tc
        conv.append({"role": "assistant", "content": asst})
        conv.append({"role": "tool", "content": _format_tool_response(out or "OK", call_id=f"call_{call_idx}")})

    if call_idx == 0:
        return None
    summary = _flatten_content(row.get("final_answer") or row.get("summary") or "Completed the requested terminal task.").strip()
    conv.append({"role": "assistant", "content": summary})
    return conv


def convert_glaive_fc_v2(row, think_open="<think>", think_close="</think>"):
    if row.get("conversations") or row.get("messages"):
        return normalize_conversation(
            row.get("conversations") or row.get("messages"),
            tools=_parse_json_maybe(row.get("tools")),
            think_open=think_open,
            think_close=think_close,
        )

    sys_raw = _flatten_content(row.get("system") or row.get("system_message")).strip()
    chat_raw = _flatten_content(row.get("chat")).strip()
    if not chat_raw:
        return None

    tools = []
    sys_clean = sys_raw
    if sys_raw:
        extracted = _extract_json_objects(sys_raw)
        tools = [o for o in extracted if isinstance(o, dict) and o.get("name")]
        first_brace = sys_raw.find("{")
        if first_brace > 0:
            sys_clean = sys_raw[:first_brace].replace("SYSTEM:", "").strip()
        else:
            sys_clean = sys_raw.replace("SYSTEM:", "").strip()

    chat_clean = _GLAIVE_EOS_RE.sub("", chat_raw).strip()
    matches = list(_GLAIVE_TURN_RE.finditer(chat_clean))
    if not matches:
        return None

    raw_msgs = []
    if sys_clean:
        raw_msgs.append({"role": "system", "content": sys_clean})

    call_idx = 0
    for i, m in enumerate(matches):
        label = m.group(1).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(chat_clean)
        body = chat_clean[start:end].strip()
        if not body:
            continue
        if label == "USER":
            raw_msgs.append({"role": "user", "content": body})
        elif label == "FUNCTION RESPONSE":
            call_idx += 1
            raw_msgs.append({"role": "tool", "tool_call_id": f"call_{call_idx}", "content": body})
        elif label == "ASSISTANT":
            calls = []

            def _pull_fc(fc_match):
                parsed = _parse_json_maybe(fc_match.group(1))
                if isinstance(parsed, dict) and parsed.get("name"):
                    calls.append(parsed)
                    return ""
                return fc_match.group(0)

            text_only = _GLAIVE_FUNC_CALL_RE.sub(_pull_fc, body).strip()
            if "<functioncall>" in text_only.lower():
                return None
            raw_msgs.append({"role": "assistant", "content": text_only, "tool_calls": calls})

    return normalize_conversation(raw_msgs, tools=tools, think_open=think_open, think_close=think_close)


def _extract_minimal_edit(old_text, new_text, context_lines=2, max_hunk_chars=1800):
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    changed = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not changed:
        return None

    first_i1 = max(0, changed[0][1] - context_lines)
    last_i2 = min(len(old_lines), changed[-1][2] + context_lines)
    first_j1 = max(0, changed[0][3] - context_lines)
    last_j2 = min(len(new_lines), changed[-1][4] + context_lines)

    old_snippet = "".join(old_lines[first_i1:last_i2])
    new_snippet = "".join(new_lines[first_j1:last_j2])
    if not old_snippet.strip() or old_snippet == new_snippet:
        return None
    if len(old_snippet) > max_hunk_chars or len(new_snippet) > max_hunk_chars:
        return None
    if old_text.count(old_snippet) != 1:
        return None
    return old_snippet, new_snippet


def convert_commitpackft(row, think_open="<think>", think_close="</think>"):
    old_file = str(row.get("old_file") or row.get("new_file") or "").strip()
    old_contents = row.get("old_contents")
    new_contents = row.get("new_contents")
    subject = str(row.get("subject") or row.get("message") or "").strip()
    if not old_file or not isinstance(old_contents, str) or not isinstance(new_contents, str) or not subject:
        return None
    if len(old_contents) < 30 or len(old_contents) > 6500 or len(new_contents) > 6500:
        return None
    first_line = subject.splitlines()[0].strip()
    if len(first_line) < 8:
        return None

    edit_pair = _extract_minimal_edit(old_contents, new_contents)
    if edit_pair is None:
        return None
    old_snippet, new_snippet = edit_pair

    edit_tools = [CLAUDE_CODE_TOOLS[1], CLAUDE_CODE_TOOLS[3], CLAUDE_CODE_TOOLS[0]]
    sys_msg = "You are an expert coding agent. Inspect files and apply exact minimal edits.\n\n" + _tools_system_block(edit_tools)
    tc_read = _format_tool_call("Read", {"file_path": old_file})
    tc_edit = _format_tool_call("Edit", {"file_path": old_file, "old_string": old_snippet, "new_string": new_snippet})
    if not tc_read or not tc_edit:
        return None

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"In `{old_file}`, make the following change: {first_line}"},
        {
            "role": "assistant",
            "content": f"{think_open}\nI should read `{old_file}` first to verify the exact surrounding context before editing.\n{think_close}\n{tc_read}",
        },
        {"role": "tool", "content": _format_tool_response(old_contents, call_id="call_1", max_chars=4500)},
        {
            "role": "assistant",
            "content": f"{think_open}\nI have the exact lines in `{old_file}`. Applying the minimal targeted edit.\n{think_close}\n{tc_edit}",
        },
        {"role": "tool", "content": _format_tool_response(f"Successfully updated {old_file}.", call_id="call_2")},
        {"role": "assistant", "content": f"Updated `{old_file}` to complete: {first_line}."},
    ]


STAGE2_CONVERTERS = {
    "swe_smith": convert_swe_smith,
    "swe_gym_openhands": convert_swe_gym_openhands,
    "nemotron_terminal": convert_nemotron_terminal,
    "xlam_60k": convert_xlam,
    "glaive_fc_v2": convert_glaive_fc_v2,
    "commitpackft": convert_commitpackft,
}


def load_custom_traces(paths, think_open="<think>", think_close="</think>"):
    loaded = []
    for raw_p in paths or []:
        p = Path(raw_p)
        if not p.exists():
            continue
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        msgs = normalize_conversation(
                            obj.get("messages") or obj.get("conversations"),
                            tools=_parse_json_maybe(obj.get("tools")),
                            think_open=think_open,
                            think_close=think_close,
                        )
                        if msgs:
                            loaded.append(msgs)
    return loaded


def generate_stage2_calibration_samples(target_n, seed=101, think_open="<think>", think_close="</think>"):
    rng = random.Random(seed)
    claude_sys = "You are a senior coding agent.\n\n" + _tools_system_block(CLAUDE_CODE_TOOLS)
    codex_sys = "You are a senior coding agent.\n\n" + _tools_system_block(CODEX_TOOLS)
    gemini_sys = "You are a senior coding agent.\n\n" + _tools_system_block(GEMINI_CLI_TOOLS)

    os_cases = [
        (
            "Windows",
            "C:\\Users\\Ali\\Desktop",
            "py -c \"import os, pathlib; d = pathlib.Path.home() / 'Desktop'; print(d); print('\\n'.join(sorted(p.name for p in d.iterdir())))\"",
            "C:\\Users\\Ali\\Desktop\nnotes.txt\nprojects\nresume.pdf",
        ),
        (
            "Linux",
            "/home/dev/Desktop",
            "python3 -c \"import pathlib; d = pathlib.Path.home() / 'Desktop'; print(d); print('\\n'.join(sorted(p.name for p in d.iterdir())))\"",
            "/home/dev/Desktop\ndocs\nscripts\nwork",
        ),
        (
            "macOS",
            "/Users/alex/Desktop",
            "python3 -c \"import pathlib; d = pathlib.Path.home() / 'Desktop'; print(d); print('\\n'.join(sorted(p.name for p in d.iterdir())))\"",
            "/Users/alex/Desktop\napp\nnotes.md\nscreenshots",
        ),
    ]

    multifile_bugs = [
        (
            "src/auth.py",
            "src/routes.py",
            "def verify_token(tok):\n    return tok.startswith('Bearer ')\n",
            "def verify_token(tok):\n    if not tok:\n        return False\n    return tok.startswith('Bearer ') and len(tok.split(' ', 1)[1].strip()) > 0\n",
            "from auth import verify_token\n\ndef handle(hdr):\n    return 200 if verify_token(hdr) else 401\n",
            "py -m unittest tests/test_auth.py",
            "FAIL: test_empty_bearer -> AttributeError: 'NoneType' object has no attribute 'startswith'",
            "Ran 5 tests in 0.004s\nOK",
            "Fixed `verify_token` in `src/auth.py` to guard against `None` and blank bearer tokens, and verified all 5 tests pass.",
        ),
        (
            "src/cache.py",
            "src/service.py",
            "class LRUCache:\n    def get(self, k):\n        return self.store[k]\n",
            "class LRUCache:\n    def get(self, k, default=None):\n        return self.store.get(k, default)\n",
            "from cache import LRUCache\n\ndef fetch(c, k):\n    return c.get(k)\n",
            "py -m unittest tests/test_cache.py",
            "ERROR: test_cache_miss -> KeyError: 'missing'",
            "Ran 6 tests in 0.005s\nOK",
            "Fixed `LRUCache.get` in `src/cache.py` to return `default=None` on misses instead of raising `KeyError`; all 6 tests pass.",
        ),
        (
            "src/pricing.py",
            "src/checkout.py",
            "def apply_discount(total, pct):\n    return total - pct\n",
            "def apply_discount(total, pct):\n    if not 0 <= pct <= 100:\n        raise ValueError('pct out of range')\n    return round(total * (1.0 - pct / 100.0), 2)\n",
            "from pricing import apply_discount\n\ndef final_price(subtotal, pct):\n    return apply_discount(subtotal, pct)\n",
            "py -m unittest tests/test_pricing.py",
            "FAIL: test_percent_discount -> AssertionError: 180 != 160.0",
            "Ran 4 tests in 0.003s\nOK",
            "Fixed `apply_discount` in `src/pricing.py` to compute percentage discounts and validate `0 <= pct <= 100`; all 4 tests pass.",
        ),
    ]

    abstention_qa = [
        ("How do I list all directories on my Desktop or home across Windows and Linux?", "On Windows PowerShell use `Get-ChildItem \"$HOME\\Desktop\" -Directory`; on Linux/macOS use `ls -d ~/Desktop/*/`. In Python, `[p.name for p in (Path.home() / 'Desktop').iterdir() if p.is_dir()]` works on every OS."),
        ("What is the difference between `git merge` and `git rebase`?", "`git merge` preserves both branch histories and creates a merge commit (or fast-forwards), while `git rebase` replays commits linearly onto the target branch tip and rewrites commit hashes."),
        ("Why did `Edit` fail when `old_string` matched multiple places?", "Include 2–3 unique surrounding lines in `old_string` so it matches exactly one location in the file."),
        ("How do I run a single Python unittest file inside `.venv` on Windows?", "Run `.venv\\Scripts\\python.exe -m unittest tests\\test_example.py`."),
        ("Explain what HTTP 403 Forbidden means on Hugging Face.", "HTTP 403 means your token is valid, but it either lacks write permissions or the target repository namespace does not match your username."),
        ("What is the difference between `bfloat16` and `float16` during LLM training?", "`bfloat16` keeps the same wide exponent range as `float32` so it avoids overflow/underflow without needing loss scaling, whereas `float16` has narrower dynamic range and needs a `GradScaler`."),
    ]

    samples = []
    i = 0
    while len(samples) < target_n:
        mode = i % 5
        i += 1

        if mode == 0:
            os_name, resolved_dir, py_cmd, out = rng.choice(os_cases)
            prompt = rng.choice([
                "List files and directories in Desktop or home based on my os?",
                "Check my OS first and list everything inside my Desktop directory.",
                "Detect the operating system and show files in the user's Desktop folder.",
            ])
            harness = rng.choice(["claude", "codex", "gemini"])
            if harness == "claude":
                sys_m = claude_sys
                tc = _format_tool_call("Bash", {"command": py_cmd})
            elif harness == "codex":
                sys_m = codex_sys
                tc = _format_tool_call("shell", {"command": py_cmd})
            else:
                sys_m = gemini_sys
                tc = _format_tool_call("run_shell_command", {"command": py_cmd})
            samples.append([
                {"role": "system", "content": sys_m},
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": f"{think_open}\nI should resolve the user's home/Desktop path dynamically via Python instead of assuming a hardcoded Linux `$HOME` or Windows path.\n{think_close}\n{tc}",
                },
                {"role": "tool", "content": _format_tool_response(out, call_id="call_1")},
                {"role": "assistant", "content": f"Detected `{resolved_dir}` ({os_name}):\n```\n{out}\n```"},
            ])

        elif mode == 1:
            f1, f2, old1, new1, code2, test_cmd, fail_out, pass_out, summary = rng.choice(multifile_bugs)
            tc_r1 = _format_tool_call("Read", {"file_path": f1})
            tc_r2 = _format_tool_call("Read", {"file_path": f2})
            tc_test1 = _format_tool_call("Bash", {"command": test_cmd})
            tc_edit = _format_tool_call("Edit", {"file_path": f1, "old_string": old1, "new_string": new1})
            tc_test2 = _format_tool_call("Bash", {"command": test_cmd})
            samples.append([
                {"role": "system", "content": claude_sys},
                {"role": "user", "content": f"Investigate the failing tests in `{f1}` and `{f2}`, fix the root cause, and verify tests pass."},
                {
                    "role": "assistant",
                    "content": f"{think_open}\nLet me read both `{f1}` and `{f2}` in parallel to understand how they interact.\n{think_close}\n{tc_r1}\n{tc_r2}",
                },
                {"role": "tool", "content": _format_tool_response(old1, call_id="call_1")},
                {"role": "tool", "content": _format_tool_response(code2, call_id="call_2")},
                {
                    "role": "assistant",
                    "content": f"{think_open}\nLet me run the unit tests first to reproduce the exact failure.\n{think_close}\n{tc_test1}",
                },
                {"role": "tool", "content": _format_tool_response(fail_out, call_id="call_3")},
                {
                    "role": "assistant",
                    "content": f"{think_open}\nThe traceback confirms the bug in `{f1}`. Applying a targeted `Edit` now.\n{think_close}\n{tc_edit}",
                },
                {"role": "tool", "content": _format_tool_response(f"Updated {f1}.", call_id="call_4")},
                {"role": "assistant", "content": tc_test2},
                {"role": "tool", "content": _format_tool_response(pass_out, call_id="call_5")},
                {"role": "assistant", "content": summary},
            ])

        elif mode == 2:
            tc_fail = _format_tool_call("Bash", {"command": "pytest -q"})
            tc_fix = _format_tool_call("Bash", {"command": ".venv\\Scripts\\python.exe -m unittest discover -s tests -p \"test_*.py\""})
            samples.append([
                {"role": "system", "content": claude_sys},
                {"role": "user", "content": "Run the test suite in this Windows repo and report the result."},
                {"role": "assistant", "content": tc_fail},
                {
                    "role": "tool",
                    "content": _format_tool_response("'pytest' is not recognized as an internal or external command.", call_id="call_1"),
                },
                {
                    "role": "assistant",
                    "content": f"{think_open}\n`pytest` is not installed globally. I should run the project's `.venv` Python with `unittest discover` instead of retrying `pytest`.\n{think_close}\n{tc_fix}",
                },
                {"role": "tool", "content": _format_tool_response("Ran 24 tests in 1.82s\n\nOK", call_id="call_2")},
                {"role": "assistant", "content": "All 24 unit tests passed via `.venv\\Scripts\\python.exe -m unittest discover -s tests -p \"test_*.py\"`."},
            ])

        elif mode == 3:
            q, a = rng.choice(abstention_qa)
            sys_m = rng.choice([claude_sys, codex_sys, gemini_sys])
            samples.append([
                {"role": "system", "content": sys_m},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ])

        else:
            tc_glob = _format_tool_call("Glob", {"pattern": "src/**/*.py"})
            tc_grep = _format_tool_call("Grep", {"pattern": "def main", "path": "scripts"})
            samples.append([
                {"role": "system", "content": claude_sys},
                {"role": "user", "content": "Find all Python source files under `src` and locate entrypoints with `def main` under `scripts`."},
                {
                    "role": "assistant",
                    "content": f"{think_open}\nThese two searches are independent, so I can invoke `Glob` and `Grep` in parallel.\n{think_close}\n{tc_glob}\n{tc_grep}",
                },
                {"role": "tool", "content": _format_tool_response("src/app.py\nsrc/server.py", call_id="call_1")},
                {"role": "tool", "content": _format_tool_response("scripts/train.py:42:def main():", call_id="call_2")},
                {"role": "assistant", "content": "Source files under `src/`: `src/app.py`, `src/server.py`.\nEntrypoints under `scripts/`: `scripts/train.py:42` (`def main()`)."},
            ])

    return samples[:target_n]


def _sample_fingerprint(messages):
    h = hashlib.sha1()
    for m in messages:
        if m.get("role") in ("user", "assistant"):
            h.update(m["role"].encode("utf-8"))
            h.update(b":")
            h.update((m.get("content") or "").strip().encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def _raw_char_len(messages):
    return sum(len(m.get("content") or "") + 16 for m in messages)


def _iter_hf_repos(spec, hf_token=None):
    from datasets import load_dataset

    last_err = None
    for entry in spec["repos"]:
        repo = entry["repo"]
        cfg = entry.get("config")
        for spl in entry.get("splits", ["train"]):
            try:
                kwargs = {"split": spl, "streaming": True}
                if hf_token:
                    kwargs["token"] = hf_token
                ds = load_dataset(repo, cfg, **kwargs) if cfg is not None else load_dataset(repo, **kwargs)
                return iter(ds), f"{repo}:{cfg or 'default'}:{spl}"
            except Exception as exc:
                last_err = exc
    raise RuntimeError(f"All repos failed for {spec['name']}: {last_err}")


def collect_stage2_iterable(
    source_name,
    iterable,
    target_n,
    max_seq_len,
    tokenizer=None,
    seen=None,
    think_open="<think>",
    think_close="</think>",
    max_scan_multiplier=10,
):
    converter = STAGE2_CONVERTERS[source_name]
    if seen is None:
        seen = set()
    kept = []
    scanned = 0
    dropped_len = 0
    dropped_invalid = 0
    max_scan = max(target_n * max_scan_multiplier, 3000)
    char_upper_bound = max_seq_len * 6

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
        if _raw_char_len(msgs) > char_upper_bound:
            dropped_len += 1
            continue
        tok_len = estimate_token_length(msgs, tokenizer=tokenizer)
        if tok_len < 24 or tok_len > max_seq_len:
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


def build_stage2_dataset(
    out_dir,
    total=50000,
    val_ratio=0.04,
    max_seq_len=4096,
    tokenizer_path=None,
    custom_traces=None,
    seed=101,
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
    local_target = max(1, total - hf_budget_total)

    if not offline:
        for spec in STAGE2_HF_SOURCES:
            name = spec["name"]
            target_n = max(1, int(round(total * spec["ratio"])))
            try:
                if custom_iterables is not None and name in custom_iterables:
                    it = iter(custom_iterables[name])
                    resolved_tag = "custom_iterable"
                else:
                    it, resolved_tag = _iter_hf_repos(spec, hf_token=hf_token)
                rows, st = collect_stage2_iterable(
                    name,
                    it,
                    target_n=target_n,
                    max_seq_len=max_seq_len,
                    tokenizer=tokenizer,
                    seen=seen,
                    think_open=think_open,
                    think_close=think_close,
                )
                st["resolved"] = resolved_tag
                all_rows.extend(rows)
                stats.append(st)
                available_sources.append((spec, it))
                print(
                    f"[build_agent_stage2] {name} ({resolved_tag}): kept {st['kept']}/{target_n} "
                    f"(scanned={st['scanned']}, dropped_len={st['dropped_len']}, invalid={st['dropped_invalid']})",
                    flush=True,
                )
            except Exception as exc:
                stats.append({"source": name, "target": target_n, "kept": 0, "error": str(exc)})
                print(f"[build_agent_stage2] warning: skipped {name}: {exc}", flush=True)

        shortfall = hf_budget_total - len(all_rows)
        if shortfall > 0 and available_sources:
            per_src = max(1, (shortfall + len(available_sources) - 1) // len(available_sources))
            for spec, it in available_sources:
                if shortfall <= 0:
                    break
                take = min(per_src, shortfall)
                extra_rows, _ = collect_stage2_iterable(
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

    custom_loaded = load_custom_traces(custom_traces, think_open=think_open, think_close=think_close)
    custom_kept = []
    for msgs in custom_loaded:
        if _raw_char_len(msgs) <= max_seq_len * 6 and estimate_token_length(msgs, tokenizer=tokenizer) <= max_seq_len:
            fp = _sample_fingerprint(msgs)
            if fp not in seen:
                seen.add(fp)
                custom_kept.append({"source": "custom_harness_traces", "messages": msgs})
    if custom_kept:
        all_rows.extend(custom_kept)
        stats.append({"source": "custom_harness_traces", "kept": len(custom_kept)})

    remaining = max(local_target - len(custom_kept), total - len(all_rows))
    if remaining > 0:
        cal_raw = generate_stage2_calibration_samples(
            remaining * 3, seed=seed, think_open=think_open, think_close=think_close
        )
        cal_kept = []
        for msgs in cal_raw:
            if len(cal_kept) >= remaining:
                break
            if estimate_token_length(msgs, tokenizer=tokenizer) <= max_seq_len:
                cal_kept.append({"source": "stage2_calibration", "messages": msgs})
        all_rows.extend(cal_kept)
        stats.append({"source": "stage2_calibration", "target": remaining, "kept": len(cal_kept)})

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
        "stage": 2,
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
        f"[build_agent_stage2] done: train={len(train_rows)} val={len(val_rows)} -> {out_path}",
        flush=True,
    )
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/agent_stage2_50k")
    p.add_argument("--total", type=int, default=50000)
    p.add_argument("--val-ratio", type=float, default=0.04)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--custom-traces", nargs="*", default=None)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--think-style", choices=["qwen3", "atomic"], default="qwen3")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    build_stage2_dataset(
        out_dir=args.out_dir,
        total=args.total,
        val_ratio=args.val_ratio,
        max_seq_len=args.max_seq_len,
        tokenizer_path=args.tokenizer,
        custom_traces=args.custom_traces,
        seed=args.seed,
        offline=args.offline,
        hf_token=args.hf_token,
        think_style=args.think_style,
    )


if __name__ == "__main__":
    main()
