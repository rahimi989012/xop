import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.memory import ProjectMemory, TaskMemory
from myagent.models import FakeProvider


def test_project_memory_read():
    tmp = Path(tempfile.mkdtemp())
    try:
        pm = ProjectMemory(tmp)
        assert pm.exists() is False
        assert pm.read() == ""
        (tmp / "AGENTS.md").write_text("Use tabs, not spaces.")
        assert pm.exists() is True
        assert pm.read() == "Use tabs, not spaces."
    finally:
        shutil.rmtree(tmp)


def test_project_memory_reaches_the_prompt():
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "AGENTS.md").write_text("ALWAYS_INCLUDE_THIS_MARKER_98213")
        seen_prompts = []

        class RecordingProvider(FakeProvider):
            def generate(self, prompt):
                seen_prompts.append(prompt)
                return super().generate(prompt)

        script = ["plan", json.dumps({"type": "final", "content": "done"})]
        agent = CodingAgent(workspace=tmp, model=RecordingProvider(script))
        agent.run("do something")
        assert any("ALWAYS_INCLUDE_THIS_MARKER_98213" in p for p in seen_prompts)
    finally:
        shutil.rmtree(tmp)


def test_task_memory_round_trip():
    tmp = Path(tempfile.mkdtemp())
    try:
        script = [
            "plan",
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "a.txt", "content": "x"}}),
            json.dumps({"type": "final", "content": "done"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script), persist_tasks=True)
        state = agent.run("write a.txt")

        tm = TaskMemory(tmp, state.task_id)
        assert tm.exists()
        loaded = tm.load()
        assert loaded["status"] == "done"
        assert loaded["files_changed"] == ["a.txt"]
        assert state.task_id in TaskMemory.list_tasks(tmp)
    finally:
        shutil.rmtree(tmp)


def test_resume_continues_from_checkpoint():
    tmp = Path(tempfile.mkdtemp())
    try:
        script1 = [
            "plan",
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "a.txt", "content": "x"}}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script1), persist_tasks=True, max_iterations=1)
        state = agent.run("multi-step task")
        assert state.status == "max_iterations_reached"
        assert (tmp / "a.txt").exists()

        from myagent.state import TaskState

        tm = TaskMemory(tmp, state.task_id)
        saved = tm.load()
        resume_state = TaskState(**saved)

        script2 = [json.dumps({"type": "final", "content": "resumed and finished"})]
        agent2 = CodingAgent(workspace=tmp, model=FakeProvider(script2), persist_tasks=True, max_iterations=5)
        final_state = agent2.run("multi-step task", resume_state=resume_state)
        assert final_state.status == "done"
        assert final_state.final_answer == "resumed and finished"
        assert final_state.task_id == state.task_id
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_project_memory_read()
    test_project_memory_reaches_the_prompt()
    test_task_memory_round_trip()
    test_resume_continues_from_checkpoint()
    print("all tests passed")
