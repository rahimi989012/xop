import ast
import json
import re
import subprocess
from pathlib import Path


class BuiltinLspServer:
    def __init__(self, root_path="."):
        self.root = Path(root_path).resolve()
        self.docs = {}

    def did_open(self, path, text):
        self.docs[str(path)] = text

    def get_text(self, path):
        if str(path) in self.docs:
            return self.docs[str(path)]
        p = self.root / path
        if p.exists() and p.is_file():
            return p.read_text(errors="replace")
        return ""

    def diagnostics(self, path):
        text = self.get_text(path)
        diags = []
        if str(path).endswith(".py"):
            try:
                ast.parse(text)
            except SyntaxError as e:
                diags.append({
                    "range": {
                        "start": {"line": (e.lineno or 1) - 1, "character": (e.offset or 1) - 1},
                        "end": {"line": (e.lineno or 1) - 1, "character": (e.offset or 1)},
                    },
                    "severity": 1,
                    "message": str(e.msg),
                    "source": "python_syntax",
                })
        return diags

    def document_symbols(self, path):
        text = self.get_text(path)
        symbols = []
        if str(path).endswith(".py"):
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append({
                            "name": node.name,
                            "kind": "function",
                            "line": node.lineno - 1,
                        })
                    elif isinstance(node, ast.ClassDef):
                        symbols.append({
                            "name": node.name,
                            "kind": "class",
                            "line": node.lineno - 1,
                        })
            except Exception:
                pass
        else:
            lines = text.splitlines()
            for i, line in enumerate(lines):
                m = re.search(r"\b(class|def|function|void|int|string)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
                if m:
                    symbols.append({"name": m.group(2), "kind": m.group(1), "line": i})
        return symbols

    def definition(self, path, line, character):
        text = self.get_text(path)
        lines = text.splitlines()
        if line >= len(lines):
            return []
        line_text = lines[line]
        word_match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", line_text[character:] if character < len(line_text) else "")
        if not word_match:
            return []
        word = word_match.group(0)

        results = []
        for f in self.root.rglob("*.py"):
            try:
                f_text = f.read_text(errors="replace")
                f_lines = f_text.splitlines()
                for idx, l in enumerate(f_lines):
                    if re.search(rf"\b(def|class)\s+{re.escape(word)}\b", l):
                        results.append({
                            "uri": f"file:///{f.as_posix()}",
                            "range": {
                                "start": {"line": idx, "character": l.find(word)},
                                "end": {"line": idx, "character": l.find(word) + len(word)},
                            },
                        })
            except Exception:
                continue
        return results

    def references(self, path, line, character):
        text = self.get_text(path)
        lines = text.splitlines()
        if line >= len(lines):
            return []
        line_text = lines[line]
        word_match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", line_text[character:] if character < len(line_text) else "")
        if not word_match:
            return []
        word = word_match.group(0)

        refs = []
        for f in self.root.rglob("*.py"):
            try:
                f_text = f.read_text(errors="replace")
                for idx, l in enumerate(f_text.splitlines()):
                    if re.search(rf"\b{re.escape(word)}\b", l):
                        refs.append({
                            "uri": f"file:///{f.as_posix()}",
                            "line": idx,
                            "text": l.strip(),
                        })
            except Exception:
                continue
        return refs

    def hover(self, path, line, character):
        symbols = self.document_symbols(path)
        for sym in symbols:
            if sym["line"] == line:
                return f"{sym['kind']} {sym['name']}"
        return f"symbol at line {line + 1}"


class LspClient:
    def __init__(self, server_command=None, root_path="."):
        self.root_path = Path(root_path).resolve()
        self.server_command = server_command
        self.proc = None
        self.req_id = 1
        self.fallback = BuiltinLspServer(self.root_path)

        if server_command:
            try:
                self.proc = subprocess.Popen(
                    server_command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=False,
                )
            except Exception:
                self.proc = None

    def _send_rpc(self, method, params):
        if not self.proc or self.proc.poll() is not None:
            return None
        body = json.dumps({"jsonrpc": "2.0", "id": self.req_id, "method": method, "params": params}).encode("utf-8")
        self.req_id += 1
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8")
        self.proc.stdin.write(header + body)
        self.proc.stdin.flush()

        line = self.proc.stdout.readline().decode("utf-8")
        length = 0
        while line and line.strip():
            if line.lower().startswith("content-length:"):
                length = int(line.split(":")[1].strip())
            line = self.proc.stdout.readline().decode("utf-8")
        if length > 0:
            res_body = self.proc.stdout.read(length).decode("utf-8")
            return json.loads(res_body).get("result")
        return None

    def initialize(self):
        if self.proc:
            res = self._send_rpc("initialize", {"rootUri": f"file:///{self.root_path.as_posix()}"})
            if res:
                return res
        return {"capabilities": {"definitionProvider": True, "referencesProvider": True}}

    def did_open(self, path, text, language_id="python"):
        self.fallback.did_open(path, text)
        if self.proc:
            self._send_rpc("textDocument/didOpen", {
                "textDocument": {
                    "uri": f"file:///{(self.root_path / path).as_posix()}",
                    "languageId": language_id,
                    "version": 1,
                    "text": text,
                }
            })

    def definition(self, path, line, character):
        if self.proc:
            res = self._send_rpc("textDocument/definition", {
                "textDocument": {"uri": f"file:///{(self.root_path / path).as_posix()}"},
                "position": {"line": line, "character": character},
            })
            if res:
                return res
        return self.fallback.definition(path, line, character)

    def references(self, path, line, character):
        if self.proc:
            res = self._send_rpc("textDocument/references", {
                "textDocument": {"uri": f"file:///{(self.root_path / path).as_posix()}"},
                "position": {"line": line, "character": character},
                "context": {"includeDeclaration": True},
            })
            if res:
                return res
        return self.fallback.references(path, line, character)

    def document_symbols(self, path):
        if self.proc:
            res = self._send_rpc("textDocument/documentSymbol", {
                "textDocument": {"uri": f"file:///{(self.root_path / path).as_posix()}"}
            })
            if res:
                return res
        return self.fallback.document_symbols(path)

    def hover(self, path, line, character):
        if self.proc:
            res = self._send_rpc("textDocument/hover", {
                "textDocument": {"uri": f"file:///{(self.root_path / path).as_posix()}"},
                "position": {"line": line, "character": character},
            })
            if res:
                return res
        return self.fallback.hover(path, line, character)

    def diagnostics(self, path):
        return self.fallback.diagnostics(path)

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

