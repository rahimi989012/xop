import re
import shlex
import subprocess
import sys
import time

from .tool_base import Tool, ToolRegistry, validate, safe_path


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read a file's contents"
    input_schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path):
        return safe_path(self.workspace, path).read_text()


class WriteFileTool(Tool):
    name = "write_file"
    description = "Write content to a file, creating or overwriting it"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    }

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path, content):
        p = safe_path(self.workspace, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {len(content)} chars to {path}"


class EditFileTool(Tool):
    name = "edit_file"
    description = "Replace one exact occurrence of a string in a file"
    input_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
        "required": ["path", "old", "new"],
    }

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path, old, new):
        p = safe_path(self.workspace, path)
        text = p.read_text()
        count = text.count(old)
        if count != 1:
            raise ValueError(f"expected exactly 1 match for old string, found {count}")
        p.write_text(text.replace(old, new, 1))
        return f"edited {path}"


class ListFilesTool(Tool):
    name = "list_files"
    description = "List files under a directory in the workspace"
    input_schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path="."):
        p = safe_path(self.workspace, path)
        return sorted(str(f.relative_to(self.workspace)) for f in p.rglob("*") if f.is_file())


class DeleteFileTool(Tool):
    name = "delete_file"
    description = "Delete a file"
    input_schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, path):
        safe_path(self.workspace, path).unlink()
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
        d.parent.mkdir(parents=True, exist_ok=True)
        s.rename(d)
        return f"moved {src} -> {dst}"


class SearchTextTool(Tool):
    name = "search_text"
    description = "Regex search across files under the workspace"
    input_schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "glob": {"type": "string"}},
        "required": ["pattern"],
    }

    def __init__(self, workspace):
        self.workspace = workspace

    def execute(self, pattern, glob="**/*.py"):
        rx = re.compile(pattern)
        hits = []
        for f in self.workspace.glob(glob):
            if not f.is_file():
                continue
            for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{f.relative_to(self.workspace)}:{i}: {line.strip()}")
        return hits[:200]


DANGEROUS_PATTERNS = [
    r"rm\s+-rf\s+/(?:\s|$)",
    r":\(\)\{.*:\|:.*\}",
    r"mkfs",
    r"dd\s+if=",
    r">\s*/dev/sd",
    r"git\s+push\s+.*(--force|-f\b)",
    r"chmod\s+-R\s+777\s+/",
]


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
        for pat in DANGEROUS_PATTERNS:
            if re.search(pat, command):
                return {"status": "blocked", "reason": pat, "command": command}

        if self.approval is not None and self.approval.policy.needs_approval(command):
            if not self.approval.request(f"run_command: {command}", "matches a risk pattern requiring approval"):
                return {"status": "denied", "command": command}

        if self.sandbox is not None:
            return self.sandbox.run(command, cwd=str(self.workspace), timeout=timeout)

        start = time.time()
        try:
            proc = subprocess.run(
                shlex.split(command), cwd=self.workspace, capture_output=True, text=True, timeout=timeout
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
        except FileNotFoundError as e:
            return {"status": "error", "error": str(e)}


class PythonTool(Tool):
    name = "run_python"
    description = "Run a python snippet with cwd set to the workspace. Uses a sandbox executor if one is configured."
    input_schema = {
        "type": "object",
        "properties": {"code": {"type": "string"}, "timeout": {"type": "number"}},
        "required": ["code"],
    }

    def __init__(self, workspace, sandbox=None):
        self.workspace = workspace
        self.sandbox = sandbox

    def execute(self, code, timeout=30):
        if self.sandbox is not None:
            tmp_dir = self.workspace / ".myagent_tmp"
            tmp_dir.mkdir(exist_ok=True)
            tmp_file = tmp_dir / f"snippet_{int(time.time() * 1000)}.py"
            tmp_file.write_text(code)
            try:
                return self.sandbox.run(
                    f"\"{sys.executable}\" {tmp_file.relative_to(self.workspace)}", cwd=str(self.workspace), timeout=timeout
                )
            finally:
                tmp_file.unlink(missing_ok=True)

        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code], cwd=self.workspace, capture_output=True, text=True, timeout=timeout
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


class GitTool(Tool):
    name = "git"
    description = "Run a git subcommand (status/diff/log/branch/checkout/add/commit/push) in the workspace. push requires an approval manager."
    input_schema = {"type": "object", "properties": {"args": {"type": "string"}}, "required": ["args"]}
    ALLOWED = {"status", "diff", "log", "branch", "checkout", "add", "commit", "push"}

    def __init__(self, workspace, approval=None):
        self.workspace = workspace
        self.approval = approval

    def execute(self, args):
        parts = shlex.split(args)
        if not parts or parts[0] not in self.ALLOWED:
            return {"status": "blocked", "reason": "subcommand not allowed", "args": args}

        if parts[0] == "push":
            if "--force" in parts or "-f" in parts:
                return {"status": "blocked", "reason": "force push not allowed", "args": args}
            if self.approval is None:
                return {"status": "blocked", "reason": "push requires an ApprovalManager, none configured", "args": args}
            if not self.approval.request(f"git push: {args}", "publishes commits to a remote"):
                return {"status": "denied", "args": args}

        proc = subprocess.run(["git"] + parts, cwd=self.workspace, capture_output=True, text=True)
        return {"stdout": proc.stdout, "stderr": proc.stderr, "exit_code": proc.returncode}


def default_tools(workspace, sandbox=None, approval=None):
    registry = ToolRegistry()
    for cls in [ReadFileTool, WriteFileTool, EditFileTool, ListFilesTool, DeleteFileTool, MoveFileTool, SearchTextTool]:
        registry.register(cls(workspace))
    registry.register(TerminalTool(workspace, sandbox=sandbox, approval=approval))
    registry.register(PythonTool(workspace, sandbox=sandbox))
    registry.register(GitTool(workspace, approval=approval))
    return registry
