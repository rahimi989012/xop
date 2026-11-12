import json
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.jsonconstrain import JsonPrefixMachine
from myagent.tools import default_tools

DECIDE = {
    "type": "object",
    "properties": {
        "type": {"enum": ["tool", "tools", "final"]},
        "tool": {"type": "string"},
        "arguments": {"type": "object"},
        "content": {"type": "string"},
    },
    "required": ["type"],
}


def machine(schema):
    return JsonPrefixMachine(schema)


def check(schema, cases):
    m = machine(schema)
    for data, want in cases:
        got = m.matches(data)
        assert got == want, f"matches({data!r}) == {got}, expected {want}"


def test_accepts_well_formed_and_rejects_broken():
    check(DECIDE, [
        (b'{"type": "final"}', True),
        (b'{"type": "tool", "tool": "read_file", "arguments": {"path": "a.py"}}', True),
        (b'{"type": "final", "content": "done"}', True),
        (b'{"type": "nope"}', False),
        (b'{"type": "final"', False),
        (b'{"type": "final"}}', False),
        (b'', False),
        (b'{"type": "final", "content": "x",}', False),
    ])


def test_type_and_prefix_are_distinct():
    m = machine(DECIDE)
    assert m.accepts(b'{"type": "final"'), "a valid prefix must be feedable"
    assert not m.matches(b'{"type": "final"'), "a bare prefix is not a complete value"
    assert m.complete(m.feed(m.initial(), b'{"type": "final"}'))
    assert not m.complete(m.feed(m.initial(), b'{"type": "fin'))


def test_required_and_additional_properties():
    strict = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }
    check(strict, [
        (b'{"path": "a.py"}', True),
        (b'{}', False),
        (b'{"other": 1}', False),
        (b'{"path": "a", "other": 1}', False),
    ])

    loose = {"type": "object", "additionalProperties": {"type": "number"}}
    check(loose, [
        (b'{"anything": 1}', True),
        (b'{"anything": "no"}', False),
        (b'{}', True),
    ])


def test_duplicate_keys_are_rejected():
    check({"type": "object", "properties": {"a": {"type": "integer"}}}, [
        (b'{"a": 1, "a": 2}', False),
    ])


def test_numbers_respect_integer_vs_float():
    check({"type": "object", "properties": {"n": {"type": "integer"}}}, [
        (b'{"n": 12}', True),
        (b'{"n": -3}', True),
        (b'{"n": 0}', True),
        (b'{"n": 1.5}', False),
        (b'{"n": 01}', False),
        (b'{"n": +1}', False),
        (b'{"n": 1e5}', False),
        (b'{"n": -}', False),
    ])
    check({"type": "object", "properties": {"n": {"type": "number"}}}, [
        (b'{"n": 1.5}', True),
        (b'{"n": -2.5e-3}', True),
        (b'{"n": 12}', True),
        (b'{"n": 1.}', False),
    ])


def test_arrays_bound_item_count_and_type():
    check({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2}, [
        (b'[1]', True),
        (b'[1, 2]', True),
        (b'[]', False),
        (b'[1, 2, 3]', False),
        (b'["a"]', False),
        (b'[1,]', False),
    ])


def test_enum_and_const():
    check({"type": "object", "properties": {"k": {"enum": ["ab", "ac"]}}}, [
        (b'{"k": "ab"}', True),
        (b'{"k": "ac"}', True),
        (b'{"k": "a"}', False),
        (b'{"k": "zz"}', False),
        (b'{"k": "abc"}', False),
    ])
    check({"type": "object", "properties": {"k": {"const": "only"}}}, [
        (b'{"k": "only"}', True),
        (b'{"k": "other"}', False),
    ])


def test_nested_objects_and_whitespace():
    schema = {
        "type": "object",
        "properties": {"outer": {"type": "object", "properties": {"inner": {"type": "boolean"}}}},
    }
    check(schema, [
        (b'{"outer": {"inner": true}}', True),
        (b'  {  "outer"  :  {  "inner"  :  false  }  }  ', True),
        (b'{"outer": {"inner": tru}}', False),
        (b'\t\n{"outer": {}}\r\n', True),
    ])


def test_string_escapes():
    schema = {"type": "object", "properties": {"s": {"type": "string"}}}
    m = machine(schema)
    assert m.matches(json.dumps({"s": "café é\n\\ \"quoted\""}).encode())
    assert m.matches(b'{"s": "\\u00e9\\t\\/"}')
    assert not m.matches(b'{"s": "bad \x01 byte"}')
    assert not m.matches(b'{"s": "unterminated')
    assert not m.matches(b'{"s": "\\q"}')


def test_undefined_schema_accepts_anything():
    m = machine({"type": "object", "properties": {"anything": {}}})
    assert m.matches(b'{"anything": {"deep": [1, "two", null, false]}}')
    starts = m.allowed_bytes(m.feed(m.initial(), b'{"anything": '))
    assert starts is not None and ord("{") in starts and ord('"') in starts
    assert ord("z") not in starts, "a bogus value byte was allowed"
    assert m.allowed_bytes(m.feed(m.initial(), b'{"anything": "')) is None


def test_allowed_bytes_narrows_the_choice():
    m = machine({"enum": ["read_file", "final"]})
    state = m.feed(m.initial(), b'"')
    allowed = m.allowed_bytes(state)
    assert {ord("r"), ord("f")} <= allowed, allowed
    assert ord("z") not in allowed
    assert ord("\\") in allowed, "an escaped spelling of an enum value is still legal"
    assert m.feed_byte(state, ord("z")) is None
    assert m.feed_byte(state, ord("r")) is not None


def test_candidate_words_exposes_legal_names():
    m = machine(DECIDE)
    assert m.allowed_text('{"ty') == frozenset({b"type"})
    assert m.allowed_text('{"type": "fi') == frozenset({b"final"})
    assert m.allowed_text('{"type": "final", ') == frozenset()
    assert m.allowed_text('{"type": "final", "') == frozenset({b"tool", b"arguments", b"content"})
    assert m.allowed_text('{"type": "final"} ') == frozenset()


def test_tool_schemas_accept_only_legal_arguments():
    tmp = Path(tempfile.mkdtemp())
    try:
        tools = default_tools(tmp)
        for name in tools.names():
            schema = tools.get(name).input_schema
            m = machine(schema)
            assert m.accepts(b"{"), f"{name} rejects an open object"
            required = set(schema.get("required", ()))
            assert m.matches(b"{}") == (not required), f"{name} disagrees about an empty object"
        read = machine(tools.get("read_file").input_schema)
        assert read.matches(json.dumps({"path": "a.py", "offset": 0, "limit": 10}).encode())
        assert not read.matches(json.dumps({"path": "a.py", "offset": "ten"}).encode())
        assert not read.matches(json.dumps({"offset": 0}).encode())
        assert not read.matches(json.dumps({"path": "a.py", "bogus": 1}).encode())
    finally:
        import shutil

        shutil.rmtree(tmp)


def test_generation_walk_never_leaves_the_grammar():
    m = machine(DECIDE)
    target = b'{"type": "tool", "tool": "read_file", "arguments": {"path": "a.py"}}'
    state = m.initial()
    for i in range(len(target)):
        allowed = m.allowed_bytes(state)
        if allowed is not None:
            assert target[i] in allowed, f"step {i} forbade a byte the target itself needs"
        state = m.feed(state, target[i:i + 1])
        assert state is not None
    assert m.complete(state)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for fn in TESTS:
        fn()
    print(f"all {len(TESTS)} tests passed")
