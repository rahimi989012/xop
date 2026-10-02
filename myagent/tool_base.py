class Tool:
    name = ""
    description = ""
    read_only = False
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


TYPE_CHECKS = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": (list, tuple),
}


def validate(schema, args):
    properties = schema.get("properties") or {}
    required = schema.get("required") or []

    missing = [k for k in required if k not in args]
    if missing:
        raise ValueError(f"missing required arguments: {missing}")

    if properties:
        unknown = [k for k in args if k not in properties]
        if unknown:
            raise ValueError(f"unknown arguments {unknown}; valid arguments are {sorted(properties)}")

    for key, value in args.items():
        spec = properties.get(key) or {}
        expected = spec.get("type")
        if value is None or expected is None:
            continue
        checker = TYPE_CHECKS.get(expected)
        if checker is not None:
            if expected in ("integer", "number") and isinstance(value, bool):
                raise ValueError(f"argument {key!r} must be of type {expected}, got boolean")
            if not isinstance(value, checker):
                raise ValueError(
                    f"argument {key!r} must be of type {expected}, got {type(value).__name__}"
                )
        choices = spec.get("enum")
        if choices is not None and value not in choices:
            raise ValueError(f"argument {key!r} must be one of {choices}, got {value!r}")
    return args


def safe_path(workspace, path):
    if not isinstance(path, str):
        raise ValueError(f"path must be a string, got {type(path).__name__}")
    workspace = workspace.resolve()
    p = (workspace / path).resolve()
    if p != workspace and workspace not in p.parents:
        raise ValueError(f"path escapes workspace: {path}")
    return p
