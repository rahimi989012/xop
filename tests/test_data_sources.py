import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gptmodel.data_sources import (
    magicoder_to_conversations,
    synthetic_tool_conversations,
    write_corpus_from_messages,
    xlam_to_conversations,
)

TMPDIR = tempfile.mkdtemp()


def test_magicoder_converter():
    rows = [
        {"problem": "write a function that reverses a list",
         "solution": "def reverse(xs):\n    return xs[::-1]"},
        {"problem": "", "solution": "empty problem is dropped"},
        {"problem": "no solution", "solution": ""},
    ]
    convs = magicoder_to_conversations(rows)
    assert len(convs) == 1
    assert convs[0]["messages"][0]["role"] == "user"
    assert convs[0]["messages"][0]["content"] == "write a function that reverses a list"
    assert convs[0]["messages"][1]["role"] == "assistant"
    assert "reverse" in convs[0]["messages"][1]["content"]


def test_xlam_converter():
    rows = [
        {
            "tools": [{"name": "get_weather",
                       "description": "Get weather",
                       "parameters": {"city": "string"}}],
            "query": "What's the weather in Paris?",
            "answers": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
        },
        {
            "tools": [],
            "query": "broken row",
            "answers": [],
        },
    ]
    convs = xlam_to_conversations(rows)
    assert len(convs) == 1
    user = convs[0]["messages"][0]["content"]
    assert "get_weather" in user and "Paris?" in user
    call = json.loads(convs[0]["messages"][1]["content"])
    assert call == {"name": "get_weather", "arguments": {"city": "Paris"}}


def test_synthetic_tool_conversations_format():
    convs = synthetic_tool_conversations(40, seed=3)
    assert len(convs) == 40

    for conv in convs:
        turns = conv["messages"]
        assert turns[0]["role"] == "user"
        assert "Task:" in turns[0]["content"]

        tool_calls = 0
        for t in turns[1:]:
            if t["role"] == "assistant":
                parsed = json.loads(t["content"])
                if parsed.get("type") == "tool":
                    tool_calls += 1
                    assert parsed["tool"] in {
                        "read_file", "write_file", "edit_file",
                        "list_files", "search_text", "run_python",
                        "run_command", "git", "ast_refactor",
                        "code_index", "lsp",
                    }
                    assert isinstance(parsed["arguments"], dict)
                else:
                    assert parsed["type"] == "final"
                    assert isinstance(parsed["content"], str)
        assert tool_calls >= 1

        for t in turns:
            assert t["role"] in ("user", "assistant")
            assert t["content"].strip()


def test_write_corpus_from_messages():
    rows = synthetic_tool_conversations(10, seed=1)
    path = f"{TMPDIR}/corpus.txt"
    write_corpus_from_messages(rows, path)
    text = Path(path).read_text(encoding="utf-8")
    assert "User: " in text and "Assistant: " in text
    assert '"type": "tool"' in text or '"type":"tool"' in text
    lines = [l for l in text.splitlines() if l.strip()]
    assert lines


def test_mixture_falls_back_offline():
    from gptmodel.data_sources import load_coding_agent_mixture

    convs = load_coding_agent_mixture(n=300, verbose=True)
    assert convs and len(convs) >= 200
    first = convs[0]["messages"][0]["content"]
    assert "Task:" in first or "User" in first or len(first) > 0


if __name__ == "__main__":
    test_magicoder_converter()
    test_xlam_converter()
    test_synthetic_tool_conversations_format()
    test_write_corpus_from_messages()
    test_mixture_falls_back_offline()
    print("all tests passed")
