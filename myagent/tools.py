import re
import shlex
import shutil
import subprocess
import sys
import time

from .tool_base import Tool, ToolRegistry, validate, safe_path

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".myagent", ".myagent_tmp", ".ruff_cache",
    ".pytest_cache", ".mypy_cache", "node_modules", ".venv", "venv", "env", ".idea",
    ".vscode", ".tox", "dist", "build", ".egg-info",
}

MAX_SEARCH_BYTES = 2_000_000


def _find_posix_shell():
    for name in ["bash", "sh"]:
        p = shutil.which(name)
        if p and "WindowsApps" not in p:
            return p
    import os
    for candidate in [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"]:
        if os.path.exists(candidate):
            return candidate
    return None


POSIX_SHELL = _find_posix_shell()


def is_ignored(relative_parts):
    return bool(set(relative_parts) & IGNORED_DIRS)


class FileTracker:
    def __init__(self, enforce=False):
        self.enforce = enforce
        self.seen = {}

    def _stamp(self, path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    def record_read(self, path):
        self.seen[str(path)] = self._stamp(path)

    def record_write(self, path):
        self.seen[str(path)] = self._stamp(path)

    def check_write(self, path):
        key = str(path)
        exists = path.exists()
        if key not in self.seen:
            if self.enforce and exists:
                raise ValueError(
                    f"refusing to modify {path.name} before reading it; call read_file first"
                )
            return
        if exists and self.seen[key] is not None and self._stamp(path) != self.seen[key]:
            raise ValueError(
                f"{path.name} changed on disk since you read it; read it again before editing"
            )


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read a file. offset is a 0-based line index, limit a line count; omit both for the whole file."
    read_only = True
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
            "line_numbers": {"type": "boolean"},
        },
        "required": ["path"],
    }

    def __init__(self, workspace, file_tracker=None):
        self.workspace = workspace
        self.file_tracker = file_tracker

    def execute(self, path, offset=0, limit=0, line_numbers=False):
        p = safe_path(self.workspace, path)
        if not p.exists():
            raise ValueError(f"file not found: {path}")
        if p.is_dir():
            raise ValueError(f"{path} is a directory; use list_files")
        text = p.read_text(errors="replace")
        if self.file_tracker is not None:
            self.file_tracker.record_read(p)
        if not offset and not limit and not line_numbers:
            return text

        lines = text.splitlines()
        start = max(0, offset)
        end = len(lines) if limit <= 0 else min(len(lines), start + limit)
        chosen = lines[start:end]
        if line_numbers:
            width = len(str(max(end, 1)))
            body = "\n".join(f"{start + i + 1:>{width}}  {line}" for i, line in enumerate(chosen))
        else:
            body = "\n".join(chosen)
        if end < len(lines):
            body += f"\n... ({len(lines) - end} more lines, continue with offset={end})"
        return body


class WriteFileTool(Tool):
    name = "write_file"
    description = "Write content to a file, creating or overwriting it"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    }

    def __init__(self, workspace, file_tracker=None):
        self.workspace = workspace
        self.file_tracker = file_tracker

    def execute(self, path, content):
        p = safe_path(self.workspace, path)
        if self.file_tracker is not None:
            self.file_tracker.check_write(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        if self.file_tracker is not None:
            self.file_tracker.record_write(p)
        return f"wrote {len(content)} chars to {path}"


class EditFileTool(Tool):
    name = "edit_file"
    description = "Replace an exact string in a file. Fails unless the string occurs once, unless replace_all is true."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string"},
            "new": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        "required": ["path", "old", "new"],
    }

    def __init__(self, workspace, file_tracker=None):
        self.workspace = workspace
        self.file_tracker = file_tracker

    def execute(self, path, old, new, replace_all=False):
        p = safe_path(self.workspace, path)
        if not p.exists():
            raise ValueError(f"file not found: {path}")
        if old == new:
            raise ValueError("old and new are identical; nothing to do")
        text = p.read_text()
        count = text.count(old)
        if count == 0:
            raise ValueError(
                f"old string not found in {path}; read the file and copy the exact text, including indentation"
            )
        if count > 1 and not replace_all:
            raise ValueError(
                f"old string appears {count} times in {path}; include more surrounding context "
                f"to make it unique, or pass replace_all true"
            )
        if self.file_tracker is not None:
            self.file_tracker.check_write(p)
        p.write_text(text.replace(old, new) if replace_all else text.replace(old, new, 1))
        if self.file_tracker is not None:
            self.file_tracker.record_write(p)
        return f"edited {path} ({count if replace_all else 1} replacement)"


class MultiEditTool(Tool):
    name = "multi_edit"
    description = (
        "Apply several edits to one file in order, all or nothing. "
        "edits is a list of objects with keys old, new and optional replace_all."
    )
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "edits": {"type": "array"}},
        "required": ["path", "edits"],
    }

    def __init__(self, workspace, file_tracker=None):
        self.workspace = workspace
        self.file_tracker = file_tracker

    def execute(self, path, edits):
        p = safe_path(self.workspace, path)
        if not p.exists():
            raise ValueError(f"file not found: {path}")
        if not edits:
            raise ValueError("edits is empty")
        text = p.read_text()
        for i, edit in enumerate(edits, 1):
            if not isinstance(edit, dict) or "old" not in edit or "new" not in edit:
                raise ValueError(f"edit {i} must be an object with keys old and new")
            old, new = edit["old"], edit["new"]
            count = text.count(old)
            if count == 0:
                raise ValueError(f"edit {i}: old string not found; no edits applied")
            if count > 1 and not edit.get("replace_all"):
                raise ValueError(f"edit {i}: old string appears {count} times; no edits applied")
            text = text.replace(old, new) if edit.get("replace_all") else text.replace(old, new, 1)
        if self.file_tracker is not None:
            self.file_tracker.check_write(p)
        p.write_text(text)
        if self.file_tracker is not None:
            self.file_tracker.record_write(p)
        return f"applied {len(edits)} edits to {path}"


class ListFilesTool(Tool):
    name = "list_files"
    description = "List files under a directory in the workspace, skipping caches and version control"
    read_only = True
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
        "required": [],
    }

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path=".", limit=400):
        p = safe_path(self.workspace, path)
        if not p.exists():
            raise ValueError(f"path not found: {path}")
        found = []
        for f in sorted(p.rglob("*")):
            if not f.is_file():
                continue
            relative = f.relative_to(self.workspace)
            if is_ignored(relative.parts[:-1]):
                continue
            found.append(str(relative))
        if limit > 0 and len(found) > limit:
            return found[:limit] + [f"... ({len(found) - limit} more files)"]
        return found


class DeleteFileTool(Tool):
    name = "delete_file"
    description = "Delete a file"
    input_schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path):
        p = safe_path(self.workspace, path)
        if not p.exists():
            raise ValueError(f"file not found: {path}")
        if p.is_dir():
            raise ValueError(f"{path} is a directory; delete_file only removes files")
        p.unlink()
        return f"deleted {path}"


class MoveFileTool(Tool):
    name = "move_file"
    description = "Move or rename a file"
    input_schema = {
        "type": "object",
        "properties": {"src": {"type": "string"}, "dst": {"type": "string"}},
        "required": ["src", "dst"],
    }

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, src, dst):
        s = safe_path(self.workspace, src)
        d = safe_path(self.workspace, dst)
        if not s.exists():
            raise ValueError(f"file not found: {src}")
        d.parent.mkdir(parents=True, exist_ok=True)
        s.rename(d)
        return f"moved {src} -> {dst}"


class SearchTextTool(Tool):
    name = "search_text"
    description = "Regex search across workspace files. glob defaults to every text file; caches are skipped."
    read_only = True
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "glob": {"type": "string"},
            "max_results": {"type": "integer"},
        },
        "required": ["pattern"],
    }

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, pattern, glob="**/*", max_results=200):
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ValueError(f"invalid regex {pattern!r}: {e}")
        limit = max_results if max_results > 0 else 200
        hits = []
        for f in sorted(self.workspace.glob(glob)):
            if not f.is_file():
                continue
            relative = f.relative_to(self.workspace)
            if is_ignored(relative.parts[:-1]):
                continue
            try:
                if f.stat().st_size > MAX_SEARCH_BYTES:
                    continue
                text = f.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{relative}:{i}: {line.strip()[:300]}")
                    if len(hits) >= limit:
                        hits.append(f"... (stopped at {limit} matches)")
                        return hits
        return hits


class TodoTool(Tool):
    name = "update_plan"
    description = (
        "Record the checklist for this task. steps is the full ordered list of short step "
        "descriptions; done is the 1-based indices already finished."
    )
    input_schema = {
        "type": "object",
        "properties": {"steps": {"type": "array"}, "done": {"type": "array"}},
        "required": ["steps"],
    }

    def __init__(self, todos):
        self.todos = todos

    def execute(self, steps, done=None):
        finished = {int(d) for d in (done or []) if isinstance(d, (int, float))}
        updated = []
        active = False
        for i, step in enumerate(steps, 1):
            if i in finished:
                status = "done"
            elif not active:
                status = "in_progress"
                active = True
            else:
                status = "pending"
            updated.append({"step": str(step), "status": status})
        self.todos[:] = updated
        return {"todos": updated, "remaining": sum(1 for t in updated if t["status"] != "done")}


DANGEROUS_PATTERNS = [
    r"rm\s+-rf\s+/(?:\s|$)",
    r":\(\)\{.*:\|:.*\}",
    r"mkfs",
    r"dd\s+if=",
    r">\s*/dev/sd",
    r"git\s+push\s+.*(--force|-f\b)",
    r"chmod\s+-R\s+777\s+/",
]

PYTHON_DANGEROUS_PATTERNS = DANGEROUS_PATTERNS + [
    r"shutil\.rmtree\s*\(\s*[\"'][/\\][\"']",
    r"shutil\.rmtree\s*\(\s*(?:os\.sep|Path\s*\(\s*[\"'][/\\][\"'])",
]


def screen(command, patterns):
    for pattern in patterns:
        if re.search(pattern, command):
            return pattern
    return None


def run_local(argv, cwd, timeout, shell=False):
    start = time.time()
    try:
        proc = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, shell=shell
        )
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "exit_code": proc.returncode,
            "duration": time.time() - start,
            "sandbox": "none",
        }
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "duration": timeout}
    except (FileNotFoundError, OSError) as e:
        return {"status": "error", "error": str(e)}


class TerminalTool(Tool):
    name = "run_command"
    description = "Run a shell command with cwd set to the workspace. Uses a sandbox executor if one is configured."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
        "required": ["command"],
    }

    def __init__(self, workspace, sandbox=None, approval=None):
        self.workspace = workspace
        self.sandbox = sandbox
        self.approval = approval

    def execute(self, command, timeout=30):
        hit = screen(command, DANGEROUS_PATTERNS)
        if hit:
            return {"status": "blocked", "reason": hit, "command": command}

        if self.approval is not None and self.approval.policy.needs_approval(command):
            if not self.approval.request(f"run_command: {command}", "matches a risk pattern requiring approval"):
                return {"status": "denied", "command": command}

        if self.sandbox is not None:
            return self.sandbox.run(command, cwd=str(self.workspace), timeout=timeout)

        if POSIX_SHELL:
            return run_local([POSIX_SHELL, "-c", command], self.workspace, timeout)
        return run_local(command, self.workspace, timeout, shell=True)


class PythonTool(Tool):
    name = "run_python"
    description = "Run a python snippet with cwd set to the workspace. Uses a sandbox executor if one is configured."
    input_schema = {
        "type": "object",
        "properties": {"code": {"type": "string"}, "timeout": {"type": "number"}},
        "required": ["code"],
    }

    def __init__(self, workspace, sandbox=None, approval=None):
        self.workspace = workspace
        self.sandbox = sandbox
        self.approval = approval

    def execute(self, code, timeout=30):
        hit = screen(code, PYTHON_DANGEROUS_PATTERNS)
        if hit:
            return {"status": "blocked", "reason": hit}

        if self.approval is not None and self.approval.policy.needs_approval(code):
            if not self.approval.request("run_python snippet", "code matches a risk pattern requiring approval"):
                return {"status": "denied"}

        if self.sandbox is not None:
            tmp_dir = self.workspace / ".myagent_tmp"
            tmp_dir.mkdir(exist_ok=True)
            tmp_file = tmp_dir / f"snippet_{int(time.time() * 1000)}.py"
            tmp_file.write_text(code)
            try:
                return self.sandbox.run(
                    f"\"{sys.executable}\" {tmp_file.relative_to(self.workspace)}",
                    cwd=str(self.workspace), timeout=timeout,
                )
            finally:
                tmp_file.unlink(missing_ok=True)

        return run_local([sys.executable, "-c", code], self.workspace, timeout)


class GitTool(Tool):
    name = "git"
    description = "Run a git subcommand (status/diff/log/branch/checkout/add/commit/push) in the workspace. push requires an approval manager."
    input_schema = {"type": "object", "properties": {"args": {"type": "string"}}, "required": ["args"]}
    ALLOWED = {"status", "diff", "log", "branch", "checkout", "add", "commit", "push", "show", "stash"}

    def __init__(self, workspace, approval=None):
        self.workspace = workspace
        self.approval = approval

    def execute(self, args):
        parts = shlex.split(args)
        if not parts or parts[0] not in self.ALLOWED:
            return {"status": "blocked", "reason": "subcommand not allowed", "args": args}

        if parts[0] == "push":
            if "--force" in parts or "-f" in parts or "--force-with-lease" in parts:
                return {"status": "blocked", "reason": "force push not allowed", "args": args}
            if self.approval is None:
                return {"status": "blocked", "reason": "push requires an ApprovalManager, none configured", "args": args}
            if not self.approval.request(f"git push: {args}", "publishes commits to a remote"):
                return {"status": "denied", "args": args}

        proc = subprocess.run(["git"] + parts, cwd=self.workspace, capture_output=True, text=True)
        return {"stdout": proc.stdout, "stderr": proc.stderr, "exit_code": proc.returncode}


class LspTool(Tool):
    name = "lsp"
    description = "Code intelligence via Language Server Protocol (definition/references/symbols/hover/diagnostics)"
    read_only = True
    input_schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["definition", "references", "symbols", "hover", "diagnostics"]},
            "path": {"type": "string"},
            "line": {"type": "integer"},
            "character": {"type": "integer"},
        },
        "required": ["action", "path"],
    }

    def __init__(self, workspace, lsp_client=None):
        self.workspace = workspace
        if lsp_client is None:
            from .lsp import LspClient
            self.lsp = LspClient(root_path=str(workspace))
            self.lsp.initialize()
        else:
            self.lsp = lsp_client

    def execute(self, action, path, line=0, character=0):
        p = safe_path(self.workspace, path)
        if action == "definition":
            return self.lsp.definition(str(p), line, character)
        elif action == "references":
            return self.lsp.references(str(p), line, character)
        elif action == "symbols":
            return self.lsp.document_symbols(str(p))
        elif action == "hover":
            return self.lsp.hover(str(p), line, character)
        elif action == "diagnostics":
            return self.lsp.diagnostics(str(p))
        return {"status": "error", "error": f"unknown action {action}"}


class AstRefactorTool(Tool):
    name = "ast_refactor"
    description = "Structural AST refactoring and syntax checking (find_function/replace_function/rename_identifier/structural_replace/validate)"
    input_schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["find_function", "replace_function", "rename_identifier", "structural_replace", "validate"]},
            "path": {"type": "string"},
            "name": {"type": "string"},
            "new_code": {"type": "string"},
            "new_name": {"type": "string"},
            "start_pattern": {"type": "string"},
        },
        "required": ["action", "path"],
    }

    def __init__(self, workspace, file_tracker=None):
        self.workspace = workspace
        self.file_tracker = file_tracker

    def execute(self, action, path, name=None, new_code=None, new_name=None, start_pattern=None):
        from .ast_tools import AstManager
        p = safe_path(self.workspace, path)
        if not p.exists():
            raise ValueError(f"file not found: {path}")

        text = p.read_text(errors="replace")
        if action == "find_function":
            fn = AstManager.find_function(text, name or "")
            if fn is None:
                return {"status": "not_found", "name": name}
            return {"status": "found", "code": fn}
        elif action == "replace_function":
            if self.file_tracker is not None:
                self.file_tracker.check_write(p)
            new_text = AstManager.replace_function(text, name or "", new_code or "")
            p.write_text(new_text)
            if self.file_tracker is not None:
                self.file_tracker.record_write(p)
            return {"status": "replaced", "path": path, "function": name}
        elif action == "rename_identifier":
            if self.file_tracker is not None:
                self.file_tracker.check_write(p)
            new_text = AstManager.rename_identifier(text, name or "", new_name or "")
            p.write_text(new_text)
            if self.file_tracker is not None:
                self.file_tracker.record_write(p)
            return {"status": "renamed", "path": path, "old": name, "new": new_name}
        elif action == "structural_replace":
            if self.file_tracker is not None:
                self.file_tracker.check_write(p)
            new_text = AstManager.structural_block_replace(text, start_pattern or "", new_code or "")
            p.write_text(new_text)
            if self.file_tracker is not None:
                self.file_tracker.record_write(p)
            return {"status": "replaced_block", "path": path}
        elif action == "validate":
            ok, err = AstManager.validate_python(text)
            return {"status": "valid" if ok else "invalid", "error": err}
        return {"status": "error", "error": f"unknown action {action}"}


class CodeIndexTool(Tool):
    name = "search_code_graph"
    description = "Hybrid BM25 + dense AST code search and HippoRAG Personalized PageRank graph lookup"
    read_only = True
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer"},
            "use_ppr": {"type": "boolean"},
        },
        "required": ["query"],
    }

    def __init__(self, workspace, use_ppr=False):
        self.workspace = workspace
        self.default_use_ppr = use_ppr
        self._retriever = None

    def _get_retriever(self):
        from .retrieval import CodeGraphRetriever
        if self._retriever is None:
            self._retriever = CodeGraphRetriever(self.workspace)
        return self._retriever

    def execute(self, query, top_k=5, use_ppr=None):
        retriever = self._get_retriever()
        flag = self.default_use_ppr if use_ppr is None else use_ppr
        return retriever.query(query, top_k=top_k, use_ppr=flag)


class CoreMemoryEditTool(Tool):
    name = "core_memory_edit"
    description = "Edit or append persistent working-context memory blocks (project/scratchpad)"
    input_schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "content": {"type": "string"},
            "mode": {"type": "string", "enum": ["replace", "append"]},
        },
        "required": ["label", "content"],
    }

    def __init__(self, memory_manager):
        self.memory_manager = memory_manager

    def execute(self, label, content, mode="replace"):
        return self.memory_manager.edit_block(label, content, mode=mode)


class ArchivalMemoryInsertTool(Tool):
    name = "archival_memory_insert"
    description = "Store a long-term semantic/episodic note into archival memory"
    input_schema = {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["content"],
    }

    def __init__(self, memory_manager):
        self.memory_manager = memory_manager

    def execute(self, content, tags=None):
        return self.memory_manager.archival_insert(content, tags=tags)


class ArchivalMemorySearchTool(Tool):
    name = "archival_memory_search"
    description = "Search persistent archival memory notes with associative link expansion"
    read_only = True
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
        "required": ["query"],
    }

    def __init__(self, memory_manager):
        self.memory_manager = memory_manager

    def execute(self, query, top_k=5):
        return self.memory_manager.archival_search(query, top_k=top_k)


def register_memory_tools(registry, memory_manager):
    registry.register(CoreMemoryEditTool(memory_manager))
    registry.register(ArchivalMemoryInsertTool(memory_manager))
    registry.register(ArchivalMemorySearchTool(memory_manager))


def default_tools(workspace, sandbox=None, approval=None, file_tracker=None, todos=None, memory_manager=None, use_ppr=False):
    registry = ToolRegistry()
    for cls in [ReadFileTool, WriteFileTool, EditFileTool, MultiEditTool]:
        registry.register(cls(workspace, file_tracker=file_tracker))
    for cls in [ListFilesTool, DeleteFileTool, MoveFileTool, SearchTextTool]:
        registry.register(cls(workspace))
    registry.register(TerminalTool(workspace, sandbox=sandbox, approval=approval))
    registry.register(PythonTool(workspace, sandbox=sandbox, approval=approval))
    registry.register(GitTool(workspace, approval=approval))
    registry.register(LspTool(workspace))
    registry.register(AstRefactorTool(workspace, file_tracker=file_tracker))
    registry.register(CodeIndexTool(workspace, use_ppr=use_ppr))
    if todos is not None:
        registry.register(TodoTool(todos))
    if memory_manager is not None:
        register_memory_tools(registry, memory_manager)
    return registry
