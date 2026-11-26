import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .context import PromptCompressor, TranscriptRenderer
from .memory import (
    CoreMemoryManager,
    EpisodicSemanticMemory,
    ProjectMemory,
    SleepTimeConsolidator,
    TaskMemory,
    TemporalMemoryGraph,
)
from .parsing import extract_action
from .runlog import RunLogger
from .state import TaskState
from .tools import FileTracker, default_tools, is_ignored, validate

SYSTEM_PROMPT = """You are an autonomous AI agent capable of coding, system administration, file engineering, testing, debugging, and general computer tasks inside a sandboxed workspace.

How to work:
- Inspect before you change: read files, inspect configurations, or check system state before modifying.
- Plan and execute: break down goals into verifiable, step-by-step actions.
- Use the right tool for the job: file operations, terminal commands, AST structural edits, language server queries, or code search.
- Verify everything: run commands or tests to prove actions succeed before finishing.
- Never report success you have not verified by running a command.
- Stay inside the workspace and respect system boundaries.

Project instructions, when present below, override these defaults."""

PLAN_PROMPT = """{static}Task: {task}

Files currently in the workspace:
{files}

Reply with a short numbered plan (at most 6 steps) as plain text. Nothing else."""

DECIDE_PROMPT = """{static}Available tools (name: description schema):
{tools}

Task: {task}

Plan:
{plan}
{todos}
Steps taken so far (oldest first; "result" is real tool output):
{history}

Reply with ONLY one JSON object, either:
{{"type": "tool", "tool": "<name>", "arguments": {{...}}}}
or, to run several independent read-only tools at once:
{{"type": "tools", "calls": [{{"tool": "<name>", "arguments": {{...}}}}]}}
or, once the task is complete and you have verified it:
{{"type": "final", "content": "<final answer for the user>"}}
No text outside the JSON object."""

REPAIR_SUFFIX = """

Your previous reply could not be parsed ({error}).
Reply with ONLY the JSON object. No prose, no code fences."""

WRITE_TOOLS = ("write_file", "edit_file", "multi_edit", "delete_file", "move_file")
RUN_TOOLS = ("run_command", "run_python")


class CodingAgent:
    def __init__(
        self, workspace, model, tools=None, max_iterations=15, max_repeat=3,
        project_memory=None, persist_tasks=False, skill_loader=None,
        approval=None, sandbox=None, verify_command=None, max_verify_retries=2,
        renderer=None, log_path=None, system_prompt=SYSTEM_PROMPT,
        require_read_before_write=False, parallel_tools=True,
        constrain_decisions=False, use_memory_systems=False,
        core_memory=None, temporal_graph=None, episodic_memory=None,
        prompt_compressor=None, sleep_consolidator=None, use_ppr=False,
    ):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.approval = approval
        self.sandbox = sandbox
        self.file_tracker = FileTracker(enforce=require_read_before_write)
        self.todos = []
        self.core_memory = core_memory if core_memory is not None else (CoreMemoryManager(self.workspace) if use_memory_systems else None)
        self.temporal_graph = temporal_graph if temporal_graph is not None else (TemporalMemoryGraph(self.workspace) if use_memory_systems else None)
        self.episodic_memory = episodic_memory if episodic_memory is not None else (EpisodicSemanticMemory(self.workspace) if use_memory_systems else None)
        self.prompt_compressor = prompt_compressor if prompt_compressor is not None else (PromptCompressor() if use_memory_systems else None)
        self.sleep_consolidator = sleep_consolidator if sleep_consolidator is not None else (
            SleepTimeConsolidator(self.workspace, episodic_memory=self.episodic_memory, temporal_graph=self.temporal_graph)
            if use_memory_systems else None
        )
        self.tools = tools or default_tools(
            self.workspace, sandbox=sandbox, approval=approval,
            file_tracker=self.file_tracker, todos=self.todos,
            memory_manager=self.core_memory, use_ppr=use_ppr,
        )
        self.max_iterations = max_iterations
        self.max_repeat = max_repeat
        self.project_memory = project_memory if project_memory is not None else ProjectMemory(self.workspace)
        self.persist_tasks = persist_tasks
        self.skill_loader = skill_loader
        self.verify_command = verify_command
        self.max_verify_retries = max_verify_retries
        self.renderer = renderer or self._fitted_renderer()
        self.system_prompt = system_prompt
        self.parallel_tools = parallel_tools
        self.constrain_decisions = constrain_decisions
        self.logger = RunLogger(log_path) if log_path else None
        self._static_cache = {}

    def _fitted_renderer(self):
        context_tokens = getattr(self.model, "context_tokens", None)
        if callable(context_tokens):
            context_tokens = context_tokens()
        if context_tokens:
            return TranscriptRenderer.fit(context_tokens)
        return TranscriptRenderer()

    def _repo_files(self, limit=200):
        files = []
        for path in sorted(self.workspace.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(self.workspace)
            if is_ignored(relative.parts[:-1]):
                continue
            files.append(str(relative))
            if len(files) >= limit:
                files.append("... (truncated)")
                break
        return "\n".join(files) if files else "(empty workspace)"

    def _static_context(self, task):
        if task in self._static_cache:
            return self._static_cache[task]
        prefix = f"{self.system_prompt}\n\n" if self.system_prompt else ""
        if self.project_memory is not None and self.project_memory.exists():
            prefix += f"Project instructions (AGENTS.md):\n{self.project_memory.read()}\n\n"
        if self.core_memory is not None:
            core_txt = self.core_memory.render()
            if core_txt:
                prefix += f"Working core memory:\n{core_txt}\n\n"
        if self.temporal_graph is not None:
            tg_txt = self.temporal_graph.render_summary(query_text=task, limit=8)
            if tg_txt:
                prefix += f"Verified workspace facts:\n{tg_txt}\n\n"
        if self.episodic_memory is not None:
            notes = self.episodic_memory.search(task, top_k=3)
            if notes:
                prefix += "Relevant past episodes:\n" + "\n".join(f"- {n['content']}" for n in notes) + "\n\n"
        if self.skill_loader is not None:
            for skill in self.skill_loader.relevant(task):
                prefix += f"Relevant skill - {skill.name}:\n{skill.instructions}\n\n"
        if self.prompt_compressor is not None and len(prefix) > 8000:
            prefix = self.prompt_compressor.compress(prefix, max_chars=8000) + "\n\n"
        self._static_cache[task] = prefix
        return prefix

    def _plan(self, task):
        prompt = PLAN_PROMPT.format(
            static=self._static_context(task), task=task, files=self._repo_files()
        )
        return self.model.generate(prompt)

    def _tool_desc(self):
        return "\n".join(
            f"{n}: {self.tools.get(n).description} {json.dumps(self.tools.get(n).input_schema)}"
            for n in self.tools.names()
        )

    def _todo_block(self):
        if not self.todos:
            return ""
        lines = "\n".join(f"  {t['status']}: {t['step']}" for t in self.todos)
        return f"\nCurrent checklist:\n{lines}\n"

    def _constrain(self):
        if not self.constrain_decisions:
            return
        install = getattr(self.model, "install_grammar", None)
        if install is None:
            return
        from .grammar import decision_schema

        install(decision_schema(self.tools.names()))

    def _decide(self, task, plan, state):
        prompt = DECIDE_PROMPT.format(
            static=self._static_context(task),
            tools=self._tool_desc(),
            task=task,
            plan=plan,
            todos=self._todo_block(),
            history=self.renderer.render(state.observations),
        )
        self._constrain()
        raw = self.model.generate(prompt)
        think_trace = None
        if "<think>" in raw and "</think>" in raw:
            think_trace = raw.split("<think>")[1].split("</think>")[0].strip()
            raw = raw.split("</think>")[1].strip()
        try:
            act = extract_action(raw)
            if think_trace and isinstance(act, dict):
                act["_think_trace"] = think_trace
            return act
        except ValueError as e:
            raw2 = self.model.generate(prompt + REPAIR_SUFFIX.format(error=e))
            if "<think>" in raw2 and "</think>" in raw2:
                raw2 = raw2.split("</think>")[1].strip()
            return extract_action(raw2)

    def _is_looping(self, state):
        def sig(o):
            return (o["tool"], json.dumps(o["arguments"], sort_keys=True, default=str))

        obs = state.observations
        if len(obs) >= self.max_repeat:
            if len({sig(o) for o in obs[-self.max_repeat:]} ) == 1:
                return True
        window = 2 * self.max_repeat
        if len(obs) >= window:
            recent = [sig(o) for o in obs[-window:]]
            if len(set(recent)) == 2 and recent[::2].count(recent[0]) == self.max_repeat:
                return True
        return False

    def _calls_from(self, action):
        if action.get("type") == "tools":
            calls = action.get("calls") or []
            return [c for c in calls if isinstance(c, dict)]
        return [{"tool": action.get("tool"), "arguments": action.get("arguments", {})}]

    def _run_one(self, tool_name, args):
        tool = self.tools.get(tool_name)
        if tool is None:
            known = ", ".join(self.tools.names())
            return {"status": "error", "error": f"unknown tool {tool_name!r}; available tools: {known}"}, False
        try:
            validate(tool.input_schema, args)
            return tool.execute(**args), True
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}, False

    def _execute(self, calls):
        resolved = [(c.get("tool"), c.get("arguments") or {}) for c in calls]
        read_only = all(
            self.tools.get(name) is not None and self.tools.get(name).read_only
            for name, _ in resolved
        )
        if self.parallel_tools and read_only and len(resolved) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(resolved))) as pool:
                futures = [pool.submit(self._run_one, name, args) for name, args in resolved]
                outcomes = [f.result() for f in futures]
        else:
            outcomes = [self._run_one(name, args) for name, args in resolved]
        return [(name, args, result, ok) for (name, args), (result, ok) in zip(resolved, outcomes)]

    def _resolve_verify_command(self):
        if self.verify_command != "auto":
            return self.verify_command
        commands = self.project_memory.test_commands() if self.project_memory else []
        return commands[0] if commands else None

    def _verify(self):
        command = self._resolve_verify_command()
        if not command:
            return None
        tool = self.tools.get("run_command")
        if tool is None:
            return None
        result = tool.execute(command=command, timeout=300)
        ok = isinstance(result, dict) and result.get("exit_code") == 0
        return {"command": command, "ok": ok, "result": result}

    def run_stream(self, task, resume_state=None):
        if resume_state is not None:
            state = resume_state
            start_step = state.current_step
            self.todos[:] = state.todos
            yield {"type": "resumed", "task_id": state.task_id, "step": start_step}
        else:
            state = TaskState(goal=task)
            yield {"type": "planning"}
            state.plan = self._plan(task)
            yield {"type": "plan", "plan": state.plan}
            start_step = 0

        if self.logger:
            self.logger.start(state, task)

        task_memory = TaskMemory(self.workspace, state.task_id) if self.persist_tasks else None
        if task_memory:
            task_memory.save(state)

        verify_failures = 0

        for i in range(start_step, self.max_iterations):
            state.current_step = i
            yield {"type": "thinking", "step": i}
            try:
                action = self._decide(task, state.plan, state)
            except ValueError as e:
                state.errors.append(str(e))
                state.status = "error"
                if self.logger:
                    self.logger.event(state, "parse_error", {"error": str(e)})
                yield {"type": "error", "error": str(e)}
                break

            if action.get("_think_trace"):
                yield {"type": "thinking_trace", "trace": action["_think_trace"]}

            if action.get("type") == "final":
                answer = action.get("content", "")
                verify = self._verify()
                if verify is not None:
                    yield {"type": "verify_result", "ok": verify["ok"], "result": verify["result"]}
                    if self.logger:
                        self.logger.event(state, "verify", {"ok": verify["ok"], "command": verify["command"]})
                    if not verify["ok"]:
                        verify_failures += 1
                        corr_prompt = f"Verification failed with: {verify['result']}. Think inside <think>...</think> on what went wrong and how to fix it."
                        corr_raw = self.model.generate(corr_prompt)
                        corr_trace = corr_raw
                        if "<think>" in corr_raw and "</think>" in corr_raw:
                            corr_trace = corr_raw.split("<think>")[1].split("</think>")[0].strip()
                        yield {"type": "self_correction", "trace": corr_trace}
                        state.observations.append({
                            "tool": "verify",
                            "arguments": {"command": verify["command"]},
                            "result": verify["result"],
                        })
                        state.observations.append({
                            "tool": "self_correction",
                            "arguments": {"thought": corr_trace},
                            "result": "correction analyzed",
                        })
                        if verify_failures > self.max_verify_retries:
                            state.status = "verification_failed"
                            state.final_answer = answer
                            yield {"type": "error", "error": "verification kept failing"}
                            break
                        if task_memory:
                            task_memory.save(state)
                        continue
                state.status = "done"
                state.final_answer = answer
                if self.logger:
                    self.logger.event(state, "completed", {"answer": answer[:400]})
                yield {"type": "completed", "answer": answer}
                break

            calls = self._calls_from(action)
            if not calls or not any(c.get("tool") for c in calls):
                message = f"action had no usable tool call: {action!r}"
                state.errors.append(message)
                state.observations.append({"tool": None, "arguments": {}, "result": {"status": "error", "error": message}})
                yield {"type": "error", "error": message}
                continue

            for name, args in [(c.get("tool"), c.get("arguments") or {}) for c in calls]:
                yield {"type": "tool_call", "tool": name, "arguments": args}

            for name, args, result, ok in self._execute(calls):
                if ok:
                    state.completed_steps.append({"tool": name, "arguments": args})
                    if name in WRITE_TOOLS:
                        changed = args.get("path") or args.get("dst")
                        if changed:
                            state.files_changed.append(changed)
                            yield {"type": "file_changed", "path": changed}
                    if name in RUN_TOOLS:
                        state.tests_run.append({"arguments": args, "result": result})
                        yield {"type": "test_result", "result": result}
                else:
                    state.failed_steps.append({"tool": name, "arguments": args})
                    state.errors.append(result.get("error", "tool failed"))

                yield {"type": "tool_result", "tool": name, "result": result}
                state.observations.append({"tool": name, "arguments": args, "result": result})
                if self.logger:
                    self.logger.event(state, "tool", {"tool": name, "ok": ok})

            state.todos = list(self.todos)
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

        state.todos = list(self.todos)
        if task_memory:
            task_memory.save(state)
        if self.logger:
            self.logger.finish(state)
        if self.sleep_consolidator is not None:
            self.sleep_consolidator.consolidate_async(state)

        yield {"type": "done", "state": state}

    def run(self, task, resume_state=None):
        last = None
        for event in self.run_stream(task, resume_state=resume_state):
            last = event
        return last["state"]

    def chat(self, message):
        return self.model.chat([{"role": "user", "content": message}])
