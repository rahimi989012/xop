# python
Conventions for Python work in this workspace.

Use `run_python` for one-off checks, `run_command` for anything needing a real interpreter invocation with arguments.
Prefer `pathlib.Path` over `os.path`. Prefer `dataclasses` over hand-rolled classes for plain data containers.
When fixing a bug, write the smallest `edit_file` patch that fixes it, then verify with `run_python` before calling the task done.
Avoid adding dependencies; check `import` availability with a quick `run_python` snippet if unsure.
