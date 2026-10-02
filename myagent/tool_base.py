class Tool:
    name = ""
    description = ""
    input_schema = {"type": "object", "properties": {}, "required": []}

    def execute(self, **kwargs):
        raise NotImplementedError


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, tool):
        self._tools[tool.name] = tool

    def get(self, name):
        return self._tools.get(name)

    def names(self):
        return list(self._tools.keys())

    def schemas(self):
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in self._tools.values()
        ]


def validate(schema, args):
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        raise ValueError(f"missing required arguments: {missing}")


def safe_path(workspace, path):
    p = (workspace / path).resolve()
    if p != workspace and workspace not in p.parents:
        raise ValueError(f"path escapes workspace: {path}")
    return p
