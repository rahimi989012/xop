import ast
import re


class AstManager:
    @staticmethod
    def validate_python(code):
        try:
            ast.parse(code)
            return True, None
        except SyntaxError as e:
            return False, f"SyntaxError at line {e.lineno}:{e.offset}: {e.msg}"

    @staticmethod
    def find_function(code, func_name):
        try:
            tree = ast.parse(code)
            lines = code.splitlines()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
                    start = node.lineno - 1
                    end = getattr(node, "end_lineno", None)
                    if end is not None:
                        return "\n".join(lines[start:end])
                    else:
                        return lines[start]
        except Exception:
            pass
        return None

    @staticmethod
    def replace_function(code, func_name, new_func_code):
        tree = ast.parse(code)
        lines = code.splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
                start = node.lineno - 1
                end = getattr(node, "end_lineno", len(lines))
                indent = len(lines[start]) - len(lines[start].lstrip())
                new_lines = []
                for l in new_func_code.splitlines():
                    if l.strip():
                        new_lines.append(" " * indent + l.lstrip())
                    else:
                        new_lines.append("")
                result = lines[:start] + new_lines + lines[end:]
                return "\n".join(result)
        raise ValueError(f"function {func_name!r} not found in code")

    @staticmethod
    def rename_identifier(code, old_name, new_name):
        tree = ast.parse(code)

        class Renamer(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id == old_name:
                    node.id = new_name
                return node

            def visit_FunctionDef(self, node):
                if node.name == old_name:
                    node.name = new_name
                self.generic_visit(node)
                return node

            def visit_ClassDef(self, node):
                if node.name == old_name:
                    node.name = new_name
                self.generic_visit(node)
                return node

        new_tree = Renamer().visit(tree)
        ast.fix_missing_locations(new_tree)
        return ast.unparse(new_tree)

    @staticmethod
    def structural_block_replace(code, start_pattern, new_content):
        lines = code.splitlines()
        start_idx = None
        for i, l in enumerate(lines):
            if re.search(start_pattern, l):
                start_idx = i
                break
        if start_idx is None:
            raise ValueError(f"pattern {start_pattern!r} not found")

        open_braces = 0
        end_idx = None
        seen_brace = False
        for i in range(start_idx, len(lines)):
            l = lines[i]
            for ch in l:
                if ch == "{":
                    open_braces += 1
                    seen_brace = True
                elif ch == "}":
                    open_braces -= 1
                    if seen_brace and open_braces == 0:
                        end_idx = i + 1
                        break
            if end_idx is not None:
                break

        if end_idx is None:
            end_idx = start_idx + 1

        indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
        new_lines = [" " * indent + nl if nl.strip() else "" for nl in new_content.splitlines()]
        result = lines[:start_idx] + new_lines + lines[end_idx:]
        return "\n".join(result)

