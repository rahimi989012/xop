import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.models import FakeProvider
from myagent.roles import AgentOrchestrator


def test_orchestrator_approves_first_try():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan1",
            json.dumps({"type": "final", "content": "attempt 1"}),
            "APPROVE: looks fine",
        ]
        orch = AgentOrchestrator(workspace=tmp, model=FakeProvider(script), max_rounds=3)
        state = orch.run("do the task")
        assert state.status == "done"
        assert state.final_answer == "attempt 1"
        assert [e["role"] for e in state.review_log] == ["coder+tester", "reviewer"]
    finally:
        shutil.rmtree(tmp)


def test_orchestrator_retries_after_requested_changes():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan1",
            json.dumps({"type": "final", "content": "attempt 1"}),
            "REQUEST_CHANGES: fix formatting",
            "plan2",
            json.dumps({"type": "final", "content": "attempt 2, addressed feedback"}),
            "APPROVE: good now",
        ]
        orch = AgentOrchestrator(workspace=tmp, model=FakeProvider(script), max_rounds=3)
        state = orch.run("do the task")
        assert state.status == "done"
        assert state.final_answer == "attempt 2, addressed feedback"
        assert [e["role"] for e in state.review_log] == ["coder+tester", "reviewer", "coder+tester", "reviewer"]
    finally:
        shutil.rmtree(tmp)


def test_orchestrator_routes_to_debugger_on_failure():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan1",
            json.dumps({"type": "tool", "tool": "list_files", "arguments": {"path": "."}}),
            "diagnosis: try finishing directly next time",
            "plan2",
            json.dumps({"type": "final", "content": "finished after debug"}),
            "APPROVE: fine",
        ]
        orch = AgentOrchestrator(workspace=tmp, model=FakeProvider(script), max_rounds=3, max_iterations=1)
        state = orch.run("do the task")
        assert state.status == "done"
        assert state.final_answer == "finished after debug"
        roles_seen = [e["role"] for e in state.review_log]
        assert roles_seen == ["coder+tester", "debugger", "coder+tester", "reviewer"]
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_orchestrator_approves_first_try()
    test_orchestrator_retries_after_requested_changes()
    test_orchestrator_routes_to_debugger_on_failure()
    print("all tests passed")
