import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.grammar import GrammarMask, decision_schema, grammar_processor

PIECES = [
    "<pad>", "<s>", "</s>",
    "{", "}", "[", "]", ",", ":", " ",
    '"', "type", "tool", "tools", "final", "content", "calls",
    "arguments", "path", "read_file", "null", "true", "false",
    '"type"', '"tool"', '"final"', '"content"', '{"', '"}', '": ', '", "',
] + list("abcdefghijklmnopqrstuvwxyz_") + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


class FakeTokenizer:
    def __init__(self, pieces=PIECES):
        self.pieces = list(pieces)
        self.vocab_size = len(pieces)
        self.pad_id = 0
        self.sos_id = 1
        self.eos_id = 2
        self.special_ids = (0, 1, 2)
        self.id_to_byte = {}
        self._piece_to_id = {p: i for i, p in enumerate(pieces)}

    def encode(self, text, add_sos_eos=False):
        return [self._piece_to_id[p] for p in text]

    def decode(self, ids, skip_special=True):
        return "".join(
            "" if (skip_special and i in self.special_ids) else self.pieces[i] for i in ids
        )


def tok():
    return FakeTokenizer()


def mask():
    return GrammarMask(decision_schema(["read_file", "list_files"]), tok())


def test_schema_is_a_union_of_three_shapes():
    schema = decision_schema(["b", "a"])
    kinds = {branch["properties"]["type"]["const"] for branch in schema["anyOf"]}
    assert kinds == {"tool", "tools", "final"}
    single = schema["anyOf"][0]
    assert single["properties"]["tool"]["enum"] == ["a", "b"]
    assert single["additionalProperties"] is False
    assert all(branch["additionalProperties"] is False for branch in schema["anyOf"])


def test_first_position_allows_only_json_starts():
    m = mask()
    t = tok()
    allowed = m.allowed_ids(m.machine.initial())
    assert t.pad_id not in allowed and t.sos_id not in allowed
    decoded = {m._decoded[i] for i in allowed if m._decoded[i]}
    assert any(d.startswith(b"{") for d in decoded), decoded


def test_only_legal_keys_are_reachable():
    m = mask()
    state = m.machine.feed(m.machine.initial(), b'{"')
    decoded = {m._decoded[i] for i in m.allowed_ids(state)}
    assert b"type" in decoded or b'"type"' in decoded
    assert b"content" in decoded or b'"content"' in decoded
    assert m.machine.feed(m.machine.initial(), b'{"path"') is None


def test_mask_never_forbids_a_byte_the_target_needs():
    m = mask()
    target = b'{"type": "final", "content": "hi"}'
    target_id = [tok()._piece_to_id[c] for c in target.decode()]
    for i in range(len(target)):
        state = m.machine.feed(m.machine.initial(), target[:i])
        assert state is not None, f"prefix {target[:i]!r} is unreachable"
        allowed = m.allowed_ids(state)
        assert target_id[i] in allowed, f"mask forbade {target[i:i+1]!r} at {i}"
    final = m.machine.feed(m.machine.initial(), target)
    assert m.machine.complete(final)


def test_eos_opens_only_when_the_value_is_complete():
    m = mask()
    t = tok()
    partial = m.machine.feed(m.machine.initial(), b'{"type": "final"')
    assert t.eos_id not in m.allowed_ids(partial), "content is still required"
    done = m.machine.feed(m.machine.initial(), b'{"type": "final", "content": "x"}')
    assert m.machine.complete(done)
    assert t.eos_id in m.allowed_ids(done)


def test_every_position_has_a_token_that_can_advance():
    m = mask()
    target = b'{"type": "tool", "tool": "read_file", "arguments": {"path": "a"}}'
    for i in range(len(target)):
        state = m.machine.feed(m.machine.initial(), target[:i])
        allowed = m.allowed_ids(state)
        hits = [t for t in allowed if m._decoded[t] and target.startswith(m._decoded[t], i)]
        assert hits, f"no masked token can advance past byte {i} of {target!r}"
    assert m.machine.complete(m.machine.feed(m.machine.initial(), target))


def test_free_text_stays_wide_open():
    m = mask()
    state = m.machine.feed(m.machine.initial(), b'{"type": "final", "content": "')
    assert m.machine.allowed_bytes(state) is None
    allowed = m.allowed_ids(state)
    assert len(allowed) > 30, len(allowed)
    assert tok().pad_id not in allowed


def test_processor_masks_the_logits():
    import torch

    m = GrammarMask(decision_schema(["list_files"]), tok())
    processor = grammar_processor(m)
    ids = tok().encode('{"type": "final", "content": "x"}')
    logits = torch.zeros(1, tok().vocab_size)
    out = processor(ids, logits)
    assert torch.isneginf(out).any(), "nothing was masked"
    assert not torch.isneginf(out[0, m.eos_id]), "a finished object must be closable"


def test_processor_accepts_flat_and_nested_id_lists():
    import torch

    m = GrammarMask(decision_schema(["list_files"]), tok())
    ids = tok().encode('{"type"')
    flat = grammar_processor(m)(ids, torch.zeros(1, tok().vocab_size))
    nested = grammar_processor(m)([ids], torch.zeros(1, tok().vocab_size))
    assert (torch.isneginf(flat) == torch.isneginf(nested)).all()


def test_processor_fails_open_on_a_desynced_sequence():
    import torch

    m = GrammarMask(decision_schema(["list_files"]), tok())
    processor = grammar_processor(m)
    junk = tok().encode("zzz{")
    out = processor(junk, torch.zeros(1, tok().vocab_size))
    assert torch.isfinite(out).any(), "a desync wiped the logits instead of failing open"


def test_processor_resumes_incrementally():
    import torch

    m = GrammarMask(decision_schema(["list_files"]), tok())
    ids = tok().encode('{"type": "final", "content": "x"}')

    resumed = grammar_processor(m)
    mid = resumed(ids[:5], torch.zeros(1, tok().vocab_size))
    assert torch.isneginf(mid).any()

    incremental = resumed(ids, torch.zeros(1, tok().vocab_size))
    fresh = grammar_processor(m)(ids, torch.zeros(1, tok().vocab_size))
    assert (torch.isneginf(incremental) == torch.isneginf(fresh)).all(), (
        "resuming from a consumed prefix disagreed with a fresh run"
    )


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    for fn in TESTS:
        fn()
    print(f"all {len(TESTS)} tests passed")
