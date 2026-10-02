import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.models import FakeProvider


def task_fix_bug():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "calc.py").write_text("def double(x):\n    return x\n")
    script = [
        "plan",
        json.dumps({"type": "tool", "tool": "edit_file", "arguments": {
            "path": "calc.py", "old": "return x", "new": "return x * 2",
        }}),
        json.dumps({"type": "tool", "tool": "run_python", "arguments": {
            "code": "import sys; sys.path.insert(0,'.'); from calc import double; assert double(3)==6; print('ok')",
        }}),
        json.dumps({"type": "final", "content": "fixed"}),
    ]
    check = lambda: "return x * 2" in (tmp / "calc.py").read_text()
    return "fix_simple_bug", tmp, "Fix double() so it actually doubles.", script, check


def task_add_file():
    tmp = Path(tempfile.mkdtemp())
    script = [
        "plan",
        json.dumps({"type": "tool", "tool": "write_file", "arguments": {
            "path": "greet.py", "content": "def greet():\n    return 'hi'\n",
        }}),
        json.dumps({"type": "final", "content": "created greet.py"}),
    ]
    check = lambda: (tmp / "greet.py").exists()
    return "add_file", tmp, "Create greet.py with a greet() function.", script, check


def task_recover_from_bad_tool():
    tmp = Path(tempfile.mkdtemp())
    script = [
        "plan",
        json.dumps({"type": "tool", "tool": "unknown_tool", "arguments": {}}),
        json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "ok.txt", "content": "recovered"}}),
        json.dumps({"type": "final", "content": "recovered from bad tool call"}),
    ]
    check = lambda: (tmp / "ok.txt").exists()
    return "recover_from_bad_tool_call", tmp, "Write ok.txt, recovering from any tool errors.", script, check


TASKS = [task_fix_bug, task_add_file, task_recover_from_bad_tool]


def run_all():
    results = []
    for task_fn in TASKS:
        name, tmp, goal, script, check = task_fn()
        start = time.time()
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        state = agent.run(goal)
        duration = time.time() - start
        success = state.status == "done" and check()
        results.append({
            "task": name,
            "success": success,
            "status": state.status,
            "iterations": state.current_step + 1,
            "tool_calls": len(state.completed_steps) + len(state.failed_steps),
            "files_changed": len(state.files_changed),
            "tests_run": len(state.tests_run),
            "errors": len(state.errors),
            "duration_s": round(duration, 3),
        })
        shutil.rmtree(tmp)
    return results


def report(results):
    passed = sum(1 for r in results if r["success"])
    print(f"{passed}/{len(results)} tasks passed\n")
    for r in results:
        mark = "PASS" if r["success"] else "FAIL"
        print(
            f"[{mark}] {r['task']}: status={r['status']} iterations={r['iterations']} "
            f"tool_calls={r['tool_calls']} tests_run={r['tests_run']} duration={r['duration_s']}s"
        )


if __name__ == "__main__":
    report(run_all())
