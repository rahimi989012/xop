import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.models import FakeProvider


def test_stream_emits_expected_event_sequence():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "1. write a.txt\n2. finish",
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "a.txt", "content": "x"}}),
            json.dumps({"type": "final", "content": "done"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        events = list(agent.run_stream("write a.txt"))
        types = [e["type"] for e in events]
        assert types == [
            "planning", "plan", "thinking", "tool_call", "file_changed",
            "tool_result", "thinking", "completed", "done",
        ]
        assert events[-1]["state"].status == "done"
        assert events[3]["tool"] == "write_file"
        assert events[4]["path"] == "a.txt"
    finally:
        shutil.rmtree(tmp)


def test_stream_run_python_emits_test_result():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan",
            json.dumps({"type": "tool", "tool": "run_python", "arguments": {"code": "print('hi')"}}),
            json.dumps({"type": "final", "content": "done"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        events = list(agent.run_stream("run something"))
        types = [e["type"] for e in events]
        assert "test_result" in types
        test_event = next(e for e in events if e["type"] == "test_result")
        assert test_event["result"]["stdout"].strip() == "hi"
    finally:
        shutil.rmtree(tmp)


def test_run_returns_same_final_state_as_stream():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = ["plan", json.dumps({"type": "final", "content": "ok"})]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        state = agent.run("do it")
        assert state.status == "done"
        assert state.final_answer == "ok"
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_stream_emits_expected_event_sequence()
    test_stream_run_python_emits_test_result()
    test_run_returns_same_final_state_as_stream()
    print("all tests passed")
