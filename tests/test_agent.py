import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.models import FakeProvider


def test_write_then_final():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "1. write hello.txt\n2. finish",
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "hello.txt", "content": "hi"}}),
            json.dumps({"type": "final", "content": "wrote hello.txt"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        state = agent.run("write hello.txt")
        assert state.status == "done"
        assert (tmp / "hello.txt").read_text() == "hi"
        assert "hello.txt" in state.files_changed
    finally:
        shutil.rmtree(tmp)


def test_loop_detection():
    tmp = Path(tempfile.mkdtemp())
    try:
        repeated_call = json.dumps({"type": "tool", "tool": "list_files", "arguments": {"path": "."}})
        script = ["plan"] + [repeated_call] * 10
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script), max_iterations=10, max_repeat=3)
        state = agent.run("loop forever")
        assert state.status == "stopped_loop_detected"
    finally:
        shutil.rmtree(tmp)


def test_unknown_tool_recovers():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan",
            json.dumps({"type": "tool", "tool": "nope", "arguments": {}}),
            json.dumps({"type": "final", "content": "done anyway"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        state = agent.run("try a bad tool")
        assert state.status == "done"
        assert len(state.failed_steps) == 1
    finally:
        shutil.rmtree(tmp)


def test_missing_argument_is_caught():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan",
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "x.txt"}}),
            json.dumps({"type": "final", "content": "done"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script))
        state = agent.run("write without content")
        assert state.status == "done"
        assert len(state.errors) == 1
        assert "content" in state.errors[0]
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_write_then_final()
    test_loop_detection()
    test_unknown_tool_recovers()
    test_missing_argument_is_caught()
    print("all tests passed")
