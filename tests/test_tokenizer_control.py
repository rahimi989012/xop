import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gptmodel.core.model import GPT
from gptmodel.inference.generation import generate_events
from gptmodel.inference.grammar import AtomicToolSchemaProcessor
from gptmodel.tokenization import DEFAULT_CONTROL_TOKENS, QwenTokenizer
from gptmodel.training.data import TextDataset


def test_rust_qwen_tokenizer_underscores_and_atomic_control_tokens():
    qwen_dir = ROOT / "checkpoints" / "qwen2.5_coder_1.5b"
    if not qwen_dir.is_dir():
        return

    tok = QwenTokenizer.load(str(qwen_dir))

    for ident in (
        "mcp__computer-use__list_dir",
        "mcp__computer-use__list_directory",
        "run_shell",
        "file_path",
        "__init__",
    ):
        ids = tok.encode(ident, add_sos_eos=False)
        decoded = tok.decode(ids, skip_special=True)
        assert decoded == ident, (ident, ids, decoded)

    assert tok.im_start_id == DEFAULT_CONTROL_TOKENS.im_start_id
    assert tok.im_end_id == DEFAULT_CONTROL_TOKENS.im_end_id
    assert tok.tool_call_start_id == DEFAULT_CONTROL_TOKENS.tool_call_start_id
    assert tok.tool_call_end_id == DEFAULT_CONTROL_TOKENS.tool_call_end_id

    assert tok.encode("<tool_call>", add_sos_eos=False) == [tok.tool_call_start_id]
    assert tok.encode("</tool_call>", add_sos_eos=False) == [tok.tool_call_end_id]
    assert tok.encode("<|think|>", add_sos_eos=False) == [tok.think_start_id]
    assert tok.encode("</|think|>", add_sos_eos=False) == [tok.think_end_id]
    assert tok.encode("<|tool_response|>", add_sos_eos=False) == [tok.tool_response_start_id]
    assert tok.encode("</|tool_response|>", add_sos_eos=False) == [tok.tool_response_end_id]


def test_text_dataset_atomic_roles_and_loss_masking():
    qwen_dir = ROOT / "checkpoints" / "qwen2.5_coder_1.5b"
    if not qwen_dir.is_dir():
        return

    tok = QwenTokenizer.load(str(qwen_dir))
    ds = TextDataset(
        [
            {
                "messages": [
                    {"role": "system", "content": "Use run_shell carefully."},
                    {"role": "user", "content": "list D"},
                    {"role": "assistant", "content": "<|think|>plan</|think|><tool_call>{\"name\":\"run_shell\",\"arguments\":{\"command\":\"dir D:\\\\\"}}</tool_call>"},
                    {"role": "tool", "content": "<|tool_response|>ok</|tool_response|>"},
                ]
            }
        ],
        tok,
        max_seq_len=256,
    )
    x, y = ds[0]
    assert x.shape == y.shape
    full_ids = x.tolist() + [y[-1].item()]
    assert tok.tool_call_start_id in full_ids
    assert tok.tool_call_end_id in full_ids
    assert tok.think_start_id in full_ids
    assert tok.think_end_id in full_ids
    assert tok.tool_response_start_id in full_ids
    assert (y[:10] == -100).all()
    assert (y != -100).any()


def test_atomic_tool_schema_processor_and_generate_events():
    qwen_dir = ROOT / "checkpoints" / "qwen2.5_coder_1.5b"
    if not qwen_dir.is_dir():
        return

    tok = QwenTokenizer.load(str(qwen_dir))
    specs = [{"name": "run_shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    proc = AtomicToolSchemaProcessor(tok, tool_specs=specs, top_k_candidates=256)

    bad_prefix = tok.encode('<tool_call>{"name": "', add_sos_eos=False)
    sp_id = tok.encode('Speak"', add_sos_eos=False)[0]
    sh_id = tok.encode('run_shell"', add_sos_eos=False)[0]

    logits = torch.full((1, tok.vocab_size), -5.0, dtype=torch.float32)
    logits[0, sp_id] = 10.0
    logits[0, sh_id] = 9.0
    masked = proc(bad_prefix, logits)
    assert masked[0, sp_id].item() == float("-inf")
    assert masked[0, sh_id].item() == 9.0

    complete_prefix = tok.encode('<tool_call>{"name": "run_shell", "arguments": {"command": "dir"}}', add_sos_eos=False)
    logits2 = torch.ones((1, tok.vocab_size), dtype=torch.float32)
    masked2 = proc(complete_prefix, logits2)
    assert masked2[0, tok.tool_call_end_id].item() == 1.0
    assert masked2[0, tok.encode("extra", add_sos_eos=False)[0]].item() == float("-inf")

    tiny = GPT(vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=16, num_layers=1, heads=2, kv_heads=1, max_length=32)
    events = list(generate_events(tiny, tok, torch.tensor([[tok.im_start_id, 10]]), max_new_tokens=3, temperature=0.0))
    assert len(events) >= 1
    assert all(ev[0] in ("control", "text_id") for ev in events)


if __name__ == "__main__":
    test_rust_qwen_tokenizer_underscores_and_atomic_control_tokens()
    test_text_dataset_atomic_roles_and_loss_masking()
    test_atomic_tool_schema_processor_and_generate_events()
    print("all tokenizer & atomic control tests passed")
