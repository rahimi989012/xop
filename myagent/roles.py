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
    system_prompt = "You are an autonomous planning agent for multi-step engineering and system tasks. Break the task into concrete, ordered steps."


class CoderRole(Role):
    name = "coder"
    system_prompt = "You are an autonomous execution agent. Implement the next step of the plan using the available tools."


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


class MctsNode:
    def __init__(self, plan_variation="", parent=None):
        self.plan_variation = plan_variation
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.state = None

    def ucb(self, c=1.414):
        import math
        if self.visits == 0:
            return float("inf")
        parent_visits = self.parent.visits if self.parent else self.visits
        return (self.value / self.visits) + c * math.sqrt(math.log(parent_visits + 1) / self.visits)


class MctsAgentOrchestrator:
    def __init__(self, workspace, model, max_simulations=3, branch_factor=2, enable_ttt=False, **agent_kwargs):
        self.workspace = Path(workspace)
        self.model = model
        self.max_simulations = max_simulations
        self.branch_factor = branch_factor
        self.enable_ttt = enable_ttt
        self.agent_kwargs = agent_kwargs

    def run(self, task):
        if self.enable_ttt and hasattr(self.model, "enable_ttt"):
            self.model.enable_ttt()

        root = MctsNode(plan_variation="primary")
        best_state = None
        best_val = -float("inf")

        try:
            for sim in range(self.max_simulations):
                node = root
                while node.children:
                    node = max(node.children, key=lambda ch: ch.ucb())

                if node.visits > 0 and len(node.children) < self.branch_factor:
                    for b in range(self.branch_factor):
                        child = MctsNode(plan_variation=f"branch_{sim}_{b}", parent=node)
                        node.children.append(child)
                    node = node.children[0]

                task_with_plan = task
                if node.plan_variation != "primary":
                    task_with_plan = f"{task}\n\nExecution strategy: {node.plan_variation}"

                agent = CodingAgent(workspace=self.workspace, model=self.model, **self.agent_kwargs)
                state = agent.run(task_with_plan)
                node.state = state

                reward = 0.0
                if state.status == "done":
                    reward = 1.0
                elif state.completed_steps:
                    reward = 0.5 * (len(state.completed_steps) / max(1, len(state.completed_steps) + len(state.failed_steps)))

                try:
                    import sys
                    from pathlib import Path as _P
                    root_gpt = str(_P(__file__).resolve().parent.parent / "gptpkg")
                    if root_gpt not in sys.path:
                        sys.path.insert(0, root_gpt)
                    from gptmodel.grpo import prm_think_reward
                    think_scores = [prm_think_reward(getattr(s, "rationale", "")) for s in state.completed_steps]
                    if think_scores:
                        reward += 0.2 * (sum(think_scores) / len(think_scores))
                except Exception:
                    pass

                if self.enable_ttt and hasattr(self.model, "adapt_from_execution"):
                    success = (state.status == "done")
                    self.model.adapt_from_execution(task_with_plan, state.final_answer or "state", success=success, steps=2)

                curr = node
                while curr is not None:
                    curr.visits += 1
                    curr.value += reward
                    curr = curr.parent

                if reward > best_val or best_state is None:
                    best_val = reward
                    best_state = state

                if best_val >= 1.0:
                    break
        finally:
            if self.enable_ttt and hasattr(self.model, "disable_ttt"):
                self.model.disable_ttt()

        return best_state

