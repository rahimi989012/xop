import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path


def jsonable(value):
    if is_dataclass(value):
        return asdict(value)
    return str(value)


class RunLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.started = None

    def _write(self, record):
        record["ts"] = time.time()
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=jsonable) + "\n")

    def start(self, state, task):
        self.started = time.time()
        self._write({"event": "start", "task_id": state.task_id, "task": task})

    def event(self, state, kind, data=None):
        record = {"event": kind, "task_id": state.task_id, "step": state.current_step}
        record.update(data or {})
        self._write(record)

    def finish(self, state):
        self._write({
            "event": "finish",
            "task_id": state.task_id,
            "status": state.status,
            "steps": state.current_step + 1,
            "files_changed": list(dict.fromkeys(state.files_changed)),
            "errors": len(state.errors),
            "elapsed": time.time() - self.started if self.started else None,
        })

    def read(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
