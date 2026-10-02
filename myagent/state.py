import uuid
from dataclasses import dataclass, field


@dataclass
class TaskState:
    goal: str
    task_id: str = ""
    plan: str = ""
    current_step: int = 0
    completed_steps: list = field(default_factory=list)
    failed_steps: list = field(default_factory=list)
    files_changed: list = field(default_factory=list)
    tests_run: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    todos: list = field(default_factory=list)
    review_log: list = field(default_factory=list)
    status: str = "in_progress"
    final_answer: str = ""

    def __post_init__(self):
        if not self.task_id:
            self.task_id = uuid.uuid4().hex[:12]
