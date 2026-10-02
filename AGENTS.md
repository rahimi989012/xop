# Project instructions for the agent

This file is read automatically by `CodingAgent` (via `ProjectMemory`) and prepended to every planning and decision prompt when it exists in the workspace. Edit it to match your actual project; this is a template, not a real policy.

## Coding style

- No comments, no docstrings.
- Prefer standard library over new dependencies.

## Test commands

- Unit tests: `python3 tests/test_agent.py` (and any other `tests/test_*.py`)
- Full eval: `python3 eval/run_eval.py`

## Architecture rules

- Tools live in `myagent/tools.py`, `myagent/tools_github.py`; new tools subclass `Tool` from `myagent/tool_base.py`.
- Model providers subclass `LLMProvider` in `myagent/models.py`.

## Forbidden operations

- Never run `git push --force` or `git push -f`.
- Never modify files outside the configured workspace.
- Don't add new third-party dependencies without saying so first.

## Preferred libraries

- Standard library only, unless there's a strong reason otherwise.

## Build / deploy

- No build step. No deployment automation exists yet - do not invent one.
