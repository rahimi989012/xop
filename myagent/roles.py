from pathlib import Path

from .agent import CodingAgent
from .state import TaskState


class Role:
    name = ""
    system_prompt = ""

    def __init__(self, model):
        self.model = model

    def run(self, task, context=""):
        prompt = f"{self.system_prompt}\n\nTask: {task}\n\nContext:\n{context}\n"
        return self.model.generate(prompt)


class PlannerRole(Role):
    name = "planner"
    system_prompt = "You are a planning agent for a coding task. Break the task into concrete, ordered steps."


class CoderRole(Role):
    name = "coder"
    system_prompt = "You are a coding agent. Implement the next step of the plan using the available tools."


class TesterRole(Role):
    name = "tester"
    system_prompt = "You are a testing agent. Decide what command would verify this change and interpret its result."


class ReviewerRole(Role):
    name = "reviewer"
    system_prompt = (
        "You are a strict code reviewer. Given a diff and the coder's final answer, "
        "reply starting with exactly APPROVE or REQUEST_CHANGES, followed by a one-line reason."
    )


class DebuggerRole(Role):
    name = "debugger"
    system_prompt = "You are a debugging agent. Given a failure status and errors, diagnose the likely root cause and propose what to try next."


class ResearchRole(Role):
    name = "researcher"
    system_prompt = "You are a research agent. Summarize what information is needed to unblock this task."


def _git_diff(agent):
    tool = agent.tools.get("git")
    if tool is None:
        return "(no git tool configured)"
    result = tool.execute(args="diff")
    if isinstance(result, dict) and result.get("exit_code") == 0:
        return result.get("stdout") or "(empty diff)"
    return "(not a git repo, or git diff unavailable)"


class AgentOrchestrator:
    def __init__(self, workspace, model, max_rounds=3, **agent_kwargs):
        self.workspace = Path(workspace)
        self.model = model
        self.max_rounds = max_rounds
        self.agent_kwargs = agent_kwargs
        self.planner = PlannerRole(model)
        self.reviewer = ReviewerRole(model)
        self.debugger = DebuggerRole(model)

    def run(self, task):
        base = CodingAgent(workspace=self.workspace, model=self.model, **self.agent_kwargs)
        transcript = []
        current_task = task
        state = None

        for round_num in range(self.max_rounds):
            state = base.run(current_task)
            transcript.append({"round": round_num, "role": "coder+tester", "status": state.status})

            if state.status != "done":
                diagnosis = self.debugger.run(
                    task, f"agent stopped with status={state.status!r}, errors={state.errors}"
                )
                transcript.append({"round": round_num, "role": "debugger", "diagnosis": diagnosis})
                current_task = f"{task}\n\nDebugger diagnosis from the previous attempt: {diagnosis}"
                continue

            diff = _git_diff(base)
            verdict = self.reviewer.run(task, f"diff:\n{diff}\n\nfinal answer: {state.final_answer}")
            transcript.append({"round": round_num, "role": "reviewer", "verdict": verdict})

            if verdict.strip().upper().startswith("APPROVE"):
                state.review_log = transcript
                return state

            current_task = f"{task}\n\nReviewer requested changes: {verdict}"

        if state is None:
            state = TaskState(goal=task, status="error")
        state.review_log = transcript
        if state.status == "done":
            state.status = "review_not_approved"
        return state
