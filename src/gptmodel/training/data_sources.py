import json
import random

CODE_TOOL_PROMPT = (
    "You are an autonomous AI agent capable of coding, system administration, and computer workflows with access to these tools:\n{tools}\n"
    "Reply with ONLY one JSON object: "
    '{{"type": "tool", "tool": "<name>", "arguments": {{...}}}} '
    'or {{"type": "final", "content": "<answer>"}}'
)

_CORE_TOOLS = [
    {
        "name": "read_file",
        "description": "Read a file's contents",
        "arguments": {"path": "string"},
    },
    {
        "name": "write_file",
        "description": "Write content to a file, creating or overwriting it",
        "arguments": {"path": "string", "content": "string"},
    },
    {
        "name": "edit_file",
        "description": "Replace one exact occurrence of a string in a file",
        "arguments": {"path": "string", "old": "string", "new": "string"},
    },
    {
        "name": "list_files",
        "description": "List files under a directory in the workspace",
        "arguments": {"path": "string"},
    },
    {
        "name": "search_text",
        "description": "Regex search across files under the workspace",
        "arguments": {"pattern": "string"},
    },
    {
        "name": "run_python",
        "description": "Run a python snippet and return stdout/stderr",
        "arguments": {"code": "string"},
    },
    {
        "name": "run_command",
        "description": "Run a shell or PowerShell command in the workspace",
        "arguments": {"command": "string"},
    },
    {
        "name": "git",
        "description": "Run a git subcommand in the workspace",
        "arguments": {"args": "string"},
    },
    {
        "name": "ast_refactor",
        "description": "Perform structural AST refactoring, search, or renaming",
        "arguments": {"path": "string", "action": "string", "symbol": "string"},
    },
    {
        "name": "code_index",
        "description": "Search code symbols and AST graph indices",
        "arguments": {"query": "string"},
    },
    {
        "name": "lsp",
        "description": "Query language server for diagnostics, definitions, and symbol references",
        "arguments": {"action": "string", "path": "string"},
    },
]


def _tools_block(tools):
    return "\n".join(
        f"- {t['name']}: {t['description']} arguments: {t['arguments']}"
        for t in tools
    )


def _code_fixture(seed, idx):
    funcs = [
        ("add", "def add(a, b):\n    return a + b\n",
         "return a - b", "return a + b"),
        ("multiply", "def multiply(a, b):\n    return a * b\n",
         "return a + b", "return a * b"),
        ("is_even", "def is_even(n):\n    return n % 2 == 0\n",
         "return n % 2 == 1", "return n % 2 == 0"),
        ("reverse", "def reverse(s):\n    return s[::-1]\n",
         "return s", "return s[::-1]"),
        ("count_words", "def count_words(text):\n    return len(text.split())\n",
         "return len(text)", "return len(text.split())"),
    ]
    rng = random.Random(seed * 1000 + idx)
    name, correct, buggy, fixed = funcs[idx % len(funcs)]
    num = idx % 50
    return name, correct, buggy, fixed, num, rng


def synthetic_tool_conversations(n=400, seed=7):
    conversations = []
    for i in range(n):
        name, correct, buggy, fixed, num, rng = _code_fixture(seed, i)
        variant = i % 8
        fname = f"{name}.py"

        if variant == 0:
            task = f"Fix the bug in {fname} so that {name}() works correctly, then verify it."
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + "\n\nTask: " + task + f"\n\n{fname} currently reads:\n```\n{buggy}\n```"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "edit_file",
                     "arguments": {"path": fname, "old": buggy.strip().splitlines()[-1],
                                   "new": fixed.strip().splitlines()[-1]}})},
                {"role": "user", "content": f"edited {fname}"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "run_python",
                     "arguments": {"code": f"from {name} import {name}; "
                                           f"assert {name}({num}, {num + 1}) is not None; print('ok')"}})},
                {"role": "user", "content": "ok"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final", "content": f"Fixed {fname}; verification passed."})},
            ]
        elif variant == 1:
            task = f"Create {fname} with a working {name}() function."
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + "\n\nTask: " + task},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "write_file",
                     "arguments": {"path": fname, "content": correct}})},
                {"role": "user", "content": f"wrote {len(correct)} chars to {fname}"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "run_python",
                     "arguments": {"code": f"import sys; sys.path.insert(0, '.'); "
                                           f"from {name} import {name}; "
                                           f"print({name}({num}, {num + 3}))"}})},
                {"role": "user", "content": str(num + num + 3)},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final", "content": f"Created {fname} with {name}(); verified."})},
            ]
        elif variant == 2:
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + f"\n\nTask: Read {fname} and tell me what it does."},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "read_file",
                     "arguments": {"path": fname}})},
                {"role": "user", "content": correct},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final",
                     "content": f"It defines {name}(), which takes arguments and returns "
                                f"the computed result."})},
            ]
        elif variant == 3:
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + "\n\nTask: list the files in the workspace, then check git status."},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "list_files",
                     "arguments": {"path": "."}})},
                {"role": "user", "content": f"['{fname}', 'main.py']"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "git", "arguments": {"args": "status"}})},
                {"role": "user", "content": "On branch main\nnothing to commit, working tree clean"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final",
                     "content": f"The workspace has {fname} and main.py; git is clean."})},
            ]
        elif variant == 4:
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + "\n\nTask: Check system python environment and run diagnostic check."},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "run_command",
                     "arguments": {"command": "python --version"}})},
                {"role": "user", "content": "Python 3.11.9"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final",
                     "content": "Verified system environment running Python 3.11.9."})},
            ]
        elif variant == 5:
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + f"\n\nTask: Refactor {fname} to rename function {name} to {name}_optimized."},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "ast_refactor",
                     "arguments": {"path": fname, "action": "rename", "symbol": f"{name}->{name}_optimized"}})},
                {"role": "user", "content": f"Refactored {fname}: renamed {name} to {name}_optimized"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final",
                     "content": f"Successfully refactored {name} to {name}_optimized in {fname} using AST analysis."})},
            ]
        elif variant == 6:
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + f"\n\nTask: Find all references and declarations of {name} in the project."},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "code_index",
                     "arguments": {"query": name}})},
                {"role": "user", "content": json.dumps({"symbol": name, "declarations": [f"{fname}:1"], "references": ["main.py:12"]})},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final",
                     "content": f"Found symbol {name} declared in {fname} at line 1 and referenced in main.py."})},
            ]
        else:
            turns = [
                {"role": "user", "content": CODE_TOOL_PROMPT.format(tools=_tools_block(_CORE_TOOLS))
                 + f"\n\nTask: Run language server diagnostics on {fname} to verify type safety."},
                {"role": "assistant", "content": json.dumps(
                    {"type": "tool", "tool": "lsp",
                     "arguments": {"action": "diagnostics", "path": fname}})},
                {"role": "user", "content": "[]"},
                {"role": "assistant", "content": json.dumps(
                    {"type": "final",
                     "content": f"LSP diagnostics clean for {fname}: 0 errors, 0 warnings."})},
            ]

        conversations.append({"messages": turns})
    return conversations


def magicoder_to_conversations(rows):
    conversations = []
    for row in rows:
        problem = (row.get("problem") or "").strip()
        solution = (row.get("solution") or "").strip()
        if not problem or not solution:
            continue
        conversations.append({"messages": [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": solution},
        ]})
    return conversations


def xlam_to_conversations(rows):
    conversations = []
    for row in rows:
        tools = row.get("tools") or []
        query = (row.get("query") or "").strip()
        answers = row.get("answers") or []
        if not tools or not query or not answers:
            continue

        tool_desc = json.dumps(tools, indent=2)
        user = (
            "You can call these functions:\n" + tool_desc +
            "\n\nRequest: " + query +
            '\nReply with ONLY a JSON object: {"name": "<function>", "arguments": {...}}'
        )

        if isinstance(answers, dict):
            answers = [answers]

        calls = []
        for ans in answers:
            if not isinstance(ans, dict):
                continue
            name = ans.get("name") or ans.get("function_name")
            args = ans.get("arguments") or ans.get("parameters") or {}
            if name is None:
                continue
            calls.append({"name": name, "arguments": args})

        if not calls:
            continue

        assistant = json.dumps(calls[0] if len(calls) == 1 else calls)
        conversations.append({"messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]})
    return conversations


def load_magicoder(n=20000):
    from datasets import load_dataset

    ds = load_dataset(
        "ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True
    )
    rows = []
    for row in ds:
        rows.append(row)
        if len(rows) >= n:
            break
    convs = magicoder_to_conversations(rows)
    return convs if convs else None


def load_xlam(n=20000):
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/xlam-function-calling-60k", split="train", streaming=True
    )
    rows = []
    for row in ds:
        rows.append(row)
        if len(rows) >= n:
            break
    convs = xlam_to_conversations(rows)
    return convs if convs else None


def load_ultrachat(n=50000):
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True
    )
    rows = []
    for row in ds:
        rows.append({"messages": row["messages"]})
        if len(rows) >= n:
            break
    return rows if rows else None


def load_coding_agent_mixture(n=50000, synthetic_share=0.15, verbose=True):
    sources = []

    for name, loader in (
        ("Magicoder (coding instructions)", load_magicoder),
        ("xlam (function calling)", load_xlam),
        ("UltraChat (general chat)", load_ultrachat),
    ):
        try:
            convs = loader(n)
        except Exception as e:
            if verbose:
                print(f"  {name}: unavailable ({type(e).__name__}: {str(e)[:70]})")
            continue
        if convs:
            if verbose:
                print(f"  {name}: {len(convs)} conversations")
            sources.append((name, convs))
            break

    if not sources:
        if verbose:
            print("  no remote dataset reachable: using offline synthetic tool-calling data")
        return synthetic_tool_conversations(max(200, int(n * 0.01)), seed=13)

    _, convs = sources[0]

    n_synth = max(0, int(len(convs) * synthetic_share))
    if n_synth:
        synth = synthetic_tool_conversations(min(n_synth, 400), seed=7)
        convs = convs[: len(convs) - len(synth)] + synth
        if verbose:
            print(f"  mixed in {len(synth)} synthetic agent-format conversations "
                  f"({len(synth) / len(convs) * 100:.0f}%)")

    return convs


def write_corpus_from_messages(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            parts = []
            for m in row["messages"]:
                role = m["role"]
                content = m["content"].strip()
                if role == "user":
                    parts.append("User: " + content)
                elif role == "assistant":
                    parts.append("Assistant: " + content)
            f.write("\n".join(parts) + "\n")
