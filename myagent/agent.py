import json
import re
from pathlib import Path

from .memory import ProjectMemory, TaskMemory
from .state import TaskState
from .tools import default_tools, validate

PLAN_PROMPT = """You are a coding agent working in a workspace.
Task: {task}
Files currently in the workspace: {files}

Reply with a short numbered plan (at most 6 steps) as plain text. Nothing else."""

DECIDE_PROMPT = """Task: {task}
Plan:
{plan}

Progress so far (most recent last):
{history}

Available tools (name: description schema):
{tools}

Reply with ONLY one JSON object, either:
{{"type": "tool", "tool": "<name>", "arguments": {{...}}}}
or, once the task is actually complete:
{{"type": "final", "content": "<final answer for the user>"}}
No text outside the JSON object."""


def _extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in model output: {text!r}")
    return json.loads(match.group(0))


class CodingAgent:
    def __init__(
        self, workspace, model, tools=None, max_iterations=15, max_repeat=3,
        project_memory=None, persist_tasks=False, skill_loader=None,
        approval=None, sandbox=None,
    ):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.approval = approval
        self.sandbox = sandbox
        self.tools = tools or default_tools(self.workspace, sandbox=sandbox, approval=approval)
        self.max_iterations = max_iterations
        self.max_repeat = max_repeat
        self.project_memory = project_memory if project_memory is not None else ProjectMemory(self.workspace)
        self.persist_tasks = persist_tasks
        self.skill_loader = skill_loader

    def _repo_files(self, limit=50):
        files = [str(f.relative_to(self.workspace)) for f in self.workspace.rglob("*") if f.is_file()]
        return files[:limit]

    def _context_prefix(self, task):
        prefix = ""
        if self.project_memory is not None and self.project_memory.exists():
            prefix += f"Project instructions (AGENTS.md):\n{self.project_memory.read()}\n\n"
        if self.skill_loader is not None:
            for skill in self.skill_loader.relevant(task):
                prefix += f"Relevant skill - {skill.name}:\n{skill.instructions}\n\n"
        return prefix

    def _plan(self, task):
        prompt = self._context_prefix(task) + PLAN_PROMPT.format(task=task, files=self._repo_files())
        return self.model.generate(prompt)

    def _tool_desc(self):
        return "\n".join(
            f"{n}: {self.tools.get(n).description} {self.tools.get(n).input_schema}"
            for n in self.tools.names()
        )

    def _decide(self, task, plan, state):
        history = "\n".join(
            f"- {o['tool']}({o['arguments']}) -> {str(o['result'])[:300]}"
            for o in state.observations[-8:]
        ) or "(none yet)"
        prompt = DECIDE_PROMPT.format(task=task, plan=plan, history=history, tools=self._tool_desc())
        raw = self.model.generate(prompt)
        try:
            return _extract_json(raw)
        except ValueError:
            raw2 = self.model.generate(prompt + "\n\nYour last reply was not valid JSON. Reply with ONLY the JSON object.")
            return _extract_json(raw2)

    def _is_looping(self, state):
        if len(state.observations) < self.max_repeat:
            return False
        last = state.observations[-self.max_repeat:]
        sig = {(o["tool"], json.dumps(o["arguments"], sort_keys=True)) for o in last}
        return len(sig) == 1

    def run_stream(self, task, resume_state=None):
        if resume_state is not None:
            state = resume_state
            start_step = state.current_step
            yield {"type": "resumed", "task_id": state.task_id, "step": start_step}
        else:
            state = TaskState(goal=task)
            yield {"type": "planning"}
            state.plan = self._plan(task)
            yield {"type": "plan", "plan": state.plan}
            start_step = 0

        task_memory = TaskMemory(self.workspace, state.task_id) if self.persist_tasks else None
        if task_memory:
            task_memory.save(state)

        for i in range(start_step, self.max_iterations):
            state.current_step = i
            yield {"type": "thinking", "step": i}
            try:
                action = self._decide(task, state.plan, state)
            except ValueError as e:
                state.errors.append(str(e))
                state.status = "error"
                yield {"type": "error", "error": str(e)}
                break

            if action.get("type") == "final":
                state.status = "done"
                state.final_answer = action.get("content", "")
                yield {"type": "completed", "answer": state.final_answer}
                break

            tool_name = action.get("tool")
            args = action.get("arguments", {})
            yield {"type": "tool_call", "tool": tool_name, "arguments": args}
            tool = self.tools.get(tool_name)

            if tool is None:
                result = {"status": "error", "error": f"unknown tool {tool_name!r}"}
                state.failed_steps.append(action)
            else:
                try:
                    validate(tool.input_schema, args)
                    result = tool.execute(**args)
                    state.completed_steps.append(action)
                    if tool.name in ("write_file", "edit_file", "delete_file", "move_file"):
                        changed = args.get("path") or args.get("dst")
                        state.files_changed.append(changed)
                        yield {"type": "file_changed", "path": changed}
                    if tool.name in ("run_command", "run_python"):
                        state.tests_run.append({"arguments": args, "result": result})
                        yield {"type": "test_result", "result": result}
                except Exception as e:
                    result = {"status": "error", "error": str(e)}
                    state.failed_steps.append(action)
                    state.errors.append(str(e))

            yield {"type": "tool_result", "tool": tool_name, "result": result}
            state.observations.append({"tool": tool_name, "arguments": args, "result": result})

            if task_memory:
                task_memory.save(state)

            if self._is_looping(state):
                state.status = "stopped_loop_detected"
                yield {"type": "error", "error": "loop detected"}
                break
        else:
            state.status = "max_iterations_reached"
            yield {"type": "error", "error": "max iterations reached"}

        if state.status == "in_progress":
            state.status = "incomplete"

        if task_memory:
            task_memory.save(state)

        yield {"type": "done", "state": state}

    def run(self, task, resume_state=None):
        last = None
        for event in self.run_stream(task, resume_state=resume_state):
            last = event
        return last["state"]

    def chat(self, message):
        return self.model.chat([{"role": "user", "content": message}])
