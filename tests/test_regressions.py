import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.context import TranscriptRenderer, format_arguments, format_result, truncate_middle
from myagent.models import FakeProvider
from myagent.parsing import extract_action
from myagent.tool_base import safe_path, validate
from myagent.tools import FileTracker, default_tools

MARKER = "ALWAYS_INCLUDE_THIS_MARKER_98213"


class RecordingProvider(FakeProvider):
    def __init__(self, script):
        super().__init__(script)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return super().generate(prompt)


def workspace():
    return Path(tempfile.mkdtemp())


def test_project_memory_reaches_the_decide_prompt():
    tmp = workspace()
    try:
        (tmp / "AGENTS.md").write_text(MARKER)
        model = RecordingProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "list_files", "arguments": {}}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        CodingAgent(workspace=tmp, model=model).run("do something")

        decide_prompts = [p for p in model.prompts if "Available tools" in p]
        assert decide_prompts, "no decide prompt was ever built"
        assert all(MARKER in p for p in decide_prompts), "AGENTS.md missing from a decide prompt"
    finally:
        shutil.rmtree(tmp)


def test_skills_reach_the_decide_prompt():
    tmp = workspace()
    try:
        class Skill:
            name = "sql-review"
            instructions = "SKILL_MARKER_4471"

        class Loader:
            def relevant(self, task):
                return [Skill()]

        model = RecordingProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "list_files", "arguments": {}}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        CodingAgent(workspace=tmp, model=model, skill_loader=Loader()).run("review sql")

        decide_prompts = [p for p in model.prompts if "Available tools" in p]
        assert all("SKILL_MARKER_4471" in p for p in decide_prompts)
    finally:
        shutil.rmtree(tmp)


def test_decide_prompt_keeps_a_stable_prefix():
    tmp = workspace()
    try:
        (tmp / "AGENTS.md").write_text(MARKER)
        model = RecordingProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "list_files", "arguments": {}}),
            json.dumps({"type": "tool", "tool": "list_files", "arguments": {"path": "."}}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        CodingAgent(workspace=tmp, model=model).run("do something")

        decide_prompts = [p for p in model.prompts if "Available tools" in p]
        assert len(decide_prompts) >= 2
        first, second = decide_prompts[0], decide_prompts[1]
        shared = 0
        for a, b in zip(first, second):
            if a != b:
                break
            shared += 1
        assert shared > len(first) * 0.5, "decide prompts diverge too early for prefix caching"
    finally:
        shutil.rmtree(tmp)


def test_large_tool_result_survives_into_the_transcript():
    tmp = workspace()
    try:
        needle = "NEEDLE_AT_LINE_900"
        body = "\n".join(f"line {i}" if i != 900 else needle for i in range(1200))
        (tmp / "big.txt").write_text(body)

        model = RecordingProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "read_file", "arguments": {"path": "big.txt"}}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        CodingAgent(workspace=tmp, model=model).run("find the needle")

        after_read = [p for p in model.prompts if "read_file" in p and "result:" in p]
        assert after_read, "no prompt contained a rendered tool result"
        assert any(needle in p for p in after_read), "a 1200-line read was clipped below usefulness"
    finally:
        shutil.rmtree(tmp)


def test_huge_arguments_are_collapsed_not_results():
    renderer = TranscriptRenderer()
    obs = [{
        "tool": "write_file",
        "arguments": {"path": "a.py", "content": "X" * 50000},
        "result": "wrote 50000 chars to a.py",
    }]
    rendered = renderer.render(obs)
    assert "XXXXXXXXXX" not in rendered, "a 50k argument was inlined verbatim"
    assert "content=<50000 chars>" in rendered
    assert "wrote 50000 chars to a.py" in rendered, "the result was dropped"


def test_transcript_respects_a_total_budget():
    renderer = TranscriptRenderer(total_budget=2000)
    obs = [
        {"tool": "read_file", "arguments": {"path": f"f{i}.py"}, "result": "Z" * 3000}
        for i in range(40)
    ]
    rendered = renderer.render(obs)
    assert len(rendered) < 12000, f"transcript grew to {len(rendered)} chars"
    assert "earlier steps omitted" in rendered
    assert "[40]" in rendered, "the newest step was dropped"


def test_truncate_middle_keeps_both_ends():
    text = "HEAD" + "m" * 5000 + "TAIL"
    out = truncate_middle(text, 400)
    assert out.startswith("HEAD")
    assert out.endswith("TAIL")
    assert len(out) <= 400


def test_format_helpers():
    assert format_arguments({}) == ""
    assert format_result({}) == "{}"
    assert format_result([]) == "(empty)"
    assert "a: 1" in format_result({"a": 1})


def test_extract_action_handles_messy_output():
    fenced = 'Sure!\n```json\n{"type": "tool", "tool": "read_file", "arguments": {"path": "a.py"}}\n```\nDone.'
    assert extract_action(fenced)["tool"] == "read_file"

    prose = 'I think {not json} then {"type": "final", "content": "ok"}'
    assert extract_action(prose)["type"] == "final"

    braces_in_string = '{"type": "final", "content": "use {} and {\\"k\\": 1}"}'
    assert extract_action(braces_in_string)["content"] == 'use {} and {"k": 1}'

    nested = '{"type": "tool", "tool": "x", "arguments": {"a": {"b": {"c": 1}}}}'
    assert extract_action(nested)["arguments"]["a"]["b"]["c"] == 1

    untagged = '{"tool": "read_file", "arguments": {"path": "a.py"}}'
    assert extract_action(untagged)["type"] == "tool"

    answer_key = '{"answer": "all done"}'
    assert extract_action(answer_key) == {"answer": "all done", "type": "final", "content": "all done"}

    try:
        extract_action("no json here at all")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on unparseable output")


def test_greedy_regex_regression():
    text = '{"type": "tool", "tool": "read_file", "arguments": {"path": "a.py"}} trailing {"junk": 1}'
    action = extract_action(text)
    assert action["tool"] == "read_file"
    assert action["arguments"] == {"path": "a.py"}


def test_validate_catches_bad_types():
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["path"],
    }
    validate(schema, {"path": "a.py", "limit": 5})

    for bad in [{"limit": 5}, {"path": 7}, {"path": "a", "limit": "x"}, {"path": "a", "limit": True}, {"path": "a", "nope": 1}]:
        try:
            validate(schema, bad)
        except ValueError:
            continue
        raise AssertionError(f"validate accepted {bad!r}")


def test_validate_allows_loose_schemas():
    validate({"type": "object", "properties": {}, "required": []}, {"anything": 1})


def test_safe_path_rejects_escapes():
    tmp = workspace()
    try:
        for bad in ["../outside.txt", "a/../../outside.txt", str(Path(tempfile.gettempdir()) / "x.txt")]:
            try:
                safe_path(tmp, bad)
            except ValueError:
                continue
            raise AssertionError(f"safe_path accepted {bad!r}")
        assert safe_path(tmp, "a/b.txt").parent.name == "a"
    finally:
        shutil.rmtree(tmp)


def test_run_python_is_screened_and_gated():
    tmp = workspace()
    try:
        asked = []

        class Policy:
            def needs_approval(self, command):
                return "rm" in command

        class Approval:
            policy = Policy()

            def request(self, action, reason=""):
                asked.append(action)
                return False

        tools = default_tools(tmp, approval=Approval())
        blocked = tools.get("run_python").execute(code="import os\nos.system('rm -rf / ')")
        assert blocked["status"] == "blocked", blocked

        denied = tools.get("run_python").execute(code="import os; os.system('rm somefile')")
        assert denied["status"] == "denied", denied
        assert asked, "run_python never consulted the approval manager"

        ok = tools.get("run_python").execute(code="print(2 + 2)")
        assert ok["exit_code"] == 0 and "4" in ok["stdout"]
    finally:
        shutil.rmtree(tmp)


def test_read_file_offset_and_limit():
    tmp = workspace()
    try:
        (tmp / "f.txt").write_text("\n".join(f"line{i}" for i in range(100)))
        tools = default_tools(tmp)
        out = tools.get("read_file").execute(path="f.txt", offset=10, limit=5, line_numbers=True)
        assert "11  line10" in out
        assert "line15" not in out
        assert "more lines" in out
        assert tools.get("read_file").execute(path="f.txt").count("\n") == 99
    finally:
        shutil.rmtree(tmp)


def test_edit_file_errors_are_actionable():
    tmp = workspace()
    try:
        (tmp / "f.py").write_text("x = 1\nx = 1\n")
        tools = default_tools(tmp)
        try:
            tools.get("edit_file").execute(path="f.py", old="x = 1", new="x = 2")
        except ValueError as e:
            assert "2 times" in str(e)
        else:
            raise AssertionError("ambiguous edit was allowed")

        tools.get("edit_file").execute(path="f.py", old="x = 1", new="x = 2", replace_all=True)
        assert (tmp / "f.py").read_text() == "x = 2\nx = 2\n"
    finally:
        shutil.rmtree(tmp)


def test_multi_edit_is_atomic():
    tmp = workspace()
    try:
        (tmp / "f.py").write_text("a = 1\nb = 2\n")
        tools = default_tools(tmp)
        try:
            tools.get("multi_edit").execute(path="f.py", edits=[
                {"old": "a = 1", "new": "a = 9"},
                {"old": "MISSING", "new": "zzz"},
            ])
        except ValueError:
            pass
        else:
            raise AssertionError("multi_edit accepted a missing anchor")
        assert (tmp / "f.py").read_text() == "a = 1\nb = 2\n", "partial edits were written"

        tools.get("multi_edit").execute(path="f.py", edits=[
            {"old": "a = 1", "new": "a = 9"},
            {"old": "b = 2", "new": "b = 8"},
        ])
        assert (tmp / "f.py").read_text() == "a = 9\nb = 8\n"
    finally:
        shutil.rmtree(tmp)


def test_read_before_write_is_opt_in():
    tmp = workspace()
    try:
        (tmp / "f.py").write_text("a = 1\n")

        relaxed = default_tools(tmp, file_tracker=FileTracker(enforce=False))
        relaxed.get("edit_file").execute(path="f.py", old="a = 1", new="a = 2")

        strict = default_tools(tmp, file_tracker=FileTracker(enforce=True))
        try:
            strict.get("edit_file").execute(path="f.py", old="a = 2", new="a = 3")
        except ValueError as e:
            assert "read_file" in str(e)
        else:
            raise AssertionError("strict tracker allowed a blind edit")

        strict.get("read_file").execute(path="f.py")
        strict.get("edit_file").execute(path="f.py", old="a = 2", new="a = 3")
        assert (tmp / "f.py").read_text() == "a = 3\n"
    finally:
        shutil.rmtree(tmp)


def test_stale_edit_is_rejected():
    tmp = workspace()
    try:
        (tmp / "f.py").write_text("a = 1\n")
        tracker = FileTracker(enforce=False)
        tools = default_tools(tmp, file_tracker=tracker)
        tools.get("read_file").execute(path="f.py")
        tracker.seen[str((tmp / "f.py").resolve())] = -1
        try:
            tools.get("edit_file").execute(path="f.py", old="a = 1", new="a = 2")
        except ValueError as e:
            assert "changed on disk" in str(e)
        else:
            raise AssertionError("a stale edit was accepted")
    finally:
        shutil.rmtree(tmp)


def test_list_files_skips_caches():
    tmp = workspace()
    try:
        (tmp / "keep.py").write_text("x")
        for junk in ["__pycache__", ".git", "node_modules"]:
            d = tmp / junk
            d.mkdir()
            (d / "junk.bin").write_text("x")
        files = default_tools(tmp).get("list_files").execute()
        assert files == ["keep.py"], files
    finally:
        shutil.rmtree(tmp)


def test_unknown_tool_lists_alternatives():
    tmp = workspace()
    try:
        model = FakeProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "nosuchtool", "arguments": {}}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        state = CodingAgent(workspace=tmp, model=model).run("x")
        assert state.status == "done"
        error = state.observations[0]["result"]["error"]
        assert "unknown tool" in error and "read_file" in error
    finally:
        shutil.rmtree(tmp)


def test_parallel_read_only_calls():
    tmp = workspace()
    try:
        (tmp / "a.txt").write_text("AAA")
        (tmp / "b.txt").write_text("BBB")
        model = FakeProvider([
            "plan",
            json.dumps({"type": "tools", "calls": [
                {"tool": "read_file", "arguments": {"path": "a.txt"}},
                {"tool": "read_file", "arguments": {"path": "b.txt"}},
            ]}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        state = CodingAgent(workspace=tmp, model=model).run("read both")
        assert state.status == "done"
        assert [o["result"] for o in state.observations] == ["AAA", "BBB"]
    finally:
        shutil.rmtree(tmp)


def test_verification_gate_blocks_a_false_final():
    tmp = workspace()
    try:
        (tmp / "AGENTS.md").write_text("## Test commands\n\n- `python -c \"raise SystemExit(1)\"`\n")
        model = FakeProvider([
            "plan",
            json.dumps({"type": "final", "content": "all good"}),
            json.dumps({"type": "final", "content": "still good"}),
            json.dumps({"type": "final", "content": "honestly good"}),
        ])
        agent = CodingAgent(workspace=tmp, model=model, verify_command="auto", max_verify_retries=1)
        assert agent._resolve_verify_command() == 'python -c "raise SystemExit(1)"'
        state = agent.run("do it")
        assert state.status == "verification_failed", state.status
    finally:
        shutil.rmtree(tmp)


def test_verification_gate_passes_a_true_final():
    tmp = workspace()
    try:
        model = FakeProvider(["plan", json.dumps({"type": "final", "content": "all good"})])
        agent = CodingAgent(workspace=tmp, model=model, verify_command="cd .")
        state = agent.run("do it")
        assert state.status == "done", state.status
    finally:
        shutil.rmtree(tmp)


def test_verification_is_off_by_default():
    tmp = workspace()
    try:
        model = FakeProvider(["plan", json.dumps({"type": "final", "content": "done"})])
        events = list(CodingAgent(workspace=tmp, model=model).run_stream("x"))
        assert not [e for e in events if e["type"] == "verify_result"]
    finally:
        shutil.rmtree(tmp)


def test_todo_state_reaches_the_prompt():
    tmp = workspace()
    try:
        model = RecordingProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "update_plan", "arguments": {
                "steps": ["read the file", "fix the bug", "run tests"], "done": [1],
            }}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        state = CodingAgent(workspace=tmp, model=model).run("x")
        assert [t["status"] for t in state.todos] == ["done", "in_progress", "pending"]
        assert any("Current checklist" in p and "fix the bug" in p for p in model.prompts)
    finally:
        shutil.rmtree(tmp)


def test_oscillation_is_detected():
    tmp = workspace()
    try:
        a = json.dumps({"type": "tool", "tool": "list_files", "arguments": {"path": "."}})
        b = json.dumps({"type": "tool", "tool": "list_files", "arguments": {}})
        model = FakeProvider(["plan"] + [a, b] * 10)
        state = CodingAgent(workspace=tmp, model=model, max_repeat=3, max_iterations=30).run("x")
        assert state.status == "stopped_loop_detected"
        assert len(state.observations) <= 8
    finally:
        shutil.rmtree(tmp)


def test_run_log_is_written():
    tmp = workspace()
    try:
        log = tmp / "logs" / "run.jsonl"
        model = FakeProvider([
            "plan",
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "a.txt", "content": "x"}}),
            json.dumps({"type": "final", "content": "done"}),
        ])
        CodingAgent(workspace=tmp, model=model, log_path=log).run("x")

        from myagent.runlog import RunLogger

        records = RunLogger(log).read()
        kinds = [r["event"] for r in records]
        assert kinds[0] == "start" and kinds[-1] == "finish"
        assert "tool" in kinds and "completed" in kinds
        assert records[-1]["status"] == "done"
        assert records[-1]["files_changed"] == ["a.txt"]
    finally:
        shutil.rmtree(tmp)


def test_project_memory_parses_test_commands():
    tmp = workspace()
    try:
        (tmp / "AGENTS.md").write_text(
            "# P\n\n## Test commands\n\n"
            "- Unit tests: `python3 tests/test_agent.py` (and any other `tests/test_*.py`)\n"
            "- Full eval: `python3 eval/run_eval.py`\n\n"
            "## Forbidden\n\n- `git push --force`\n"
        )
        from myagent.memory import ProjectMemory

        commands = ProjectMemory(tmp).test_commands()
        assert commands == ["python3 tests/test_agent.py", "python3 eval/run_eval.py"], commands
    finally:
        shutil.rmtree(tmp)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for fn in TESTS:
        fn()
    print(f"all {len(TESTS)} tests passed")
