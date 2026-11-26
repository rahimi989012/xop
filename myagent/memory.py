import json
import re
from dataclasses import asdict
from pathlib import Path

HEADING = re.compile(r"^#{1,6}\s+(.*)$")
BACKTICKED = re.compile(r"`([^`]+)`")


class ProjectMemory:
    def __init__(self, workspace, filename="AGENTS.md"):
        self.path = Path(workspace) / filename

    def exists(self):
        return self.path.exists()

    def read(self):
        return self.path.read_text() if self.path.exists() else ""

    def section(self, keyword):
        lines = self.read().splitlines()
        collected = []
        inside = False
        for line in lines:
            match = HEADING.match(line)
            if match:
                inside = keyword.lower() in match.group(1).lower()
                continue
            if inside:
                collected.append(line)
        return "\n".join(collected).strip()

    def test_commands(self):
        commands = []
        for candidate in BACKTICKED.findall(self.section("test")):
            candidate = candidate.strip()
            if " " in candidate and "*" not in candidate and candidate not in commands:
                commands.append(candidate)
        return commands


class TaskMemory:
    def __init__(self, workspace, task_id):
        self.task_id = task_id
        self.dir = Path(workspace) / ".myagent" / "tasks"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{task_id}.json"

    def save(self, state):
        self.path.write_text(json.dumps(asdict(state), indent=1))

    def load(self):
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text())

    def exists(self):
        return self.path.exists()

    def delete(self):
        if self.path.exists():
            self.path.unlink()

    @staticmethod
    def list_tasks(workspace):
        d = Path(workspace) / ".myagent" / "tasks"
        if not d.exists():
            return []
        return sorted(p.stem for p in d.glob("*.json"))


from .memory_ultra import (
    CoreMemoryManager,
    EpisodicSemanticMemory,
    SleepTimeConsolidator,
    TemporalMemoryGraph,
)
