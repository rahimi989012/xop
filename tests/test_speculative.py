import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.generation import build_prompt, generate, speculative_generate
from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer

TMPDIR = tempfile.mkdtemp()


def _tiny_setup(vocab_size=400, seed=0):
    torch.manual_seed(seed)

    corpus = f"{TMPDIR}/spec_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for i in range(150):
            f.write(f"hello number {i} the quick brown fox jumps over the lazy dog {i}\n")

    tok = Tokenizer.train(corpus, f"{TMPDIR}/spec_tok", vocab_size=vocab_size)

    def build():
        return build_model(
            vocab_size=tok.vocab_size,
            pad_id=tok.pad_id,
            embed_size=64,
            num_layers=2,
            heads=4,
            kv_heads=2,
            max_length=128,
            use_checkpointing=False,
            dropout=0.0,
        )

    target = build()
    draft = build()
    draft.load_state_dict(target.state_dict())

    return tok, target, draft


def test_multitoken_with_past_is_positionwise_causal():
    torch.manual_seed(3)

    model = build_model(
        vocab_size=200, pad_id=0, embed_size=64, num_layers=2,
        heads=4, kv_heads=2, max_length=64,
        use_checkpointing=False, dropout=0.0,
    ).eval()

    prefix = torch.randint(1, 200, (1, 6))
    new = torch.randint(1, 200, (1, 3))

    with torch.no_grad():
        _, past_k, past_v = model(prefix)
        batched, _, _ = model(new, past_keys=past_k, past_values=past_v)

        sequential = []
        ck, cv = past_k, past_v
        for i in range(3):
            logits, ck, cv = model(new[:, i:i + 1], past_keys=ck, past_values=cv)
            sequential.append(logits[:, -1, :])

    for i in range(3):
        assert torch.allclose(batched[:, i, :], sequential[i], atol=1e-5)


def test_speculative_rejects_windowed_eviction_regime():
    tok, target, draft = _tiny_setup()

    windowed = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=256,
        use_checkpointing=False, dropout=0.0,
        window_size=8, sink_tokens=2,
    ).eval()
    windowed_draft = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=256,
        use_checkpointing=False, dropout=0.0,
        window_size=8, sink_tokens=2,
    ).eval()

    prompt = build_prompt(tok, "hello number " + "x" * 40, torch.device("cpu"))

    try:
        speculative_generate(
            windowed, windowed_draft, tok, prompt,
            max_new_tokens=20, num_draft_tokens=4, temperature=0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        )
        raised = False
    except ValueError:
        raised = True

    assert raised


def test_speculative_greedy_matches_plain_generate():
    tok, target, draft = _tiny_setup()

    prompt = build_prompt(tok, "hello number", torch.device("cpu"))

    plain = generate(
        target, tok, prompt,
        max_new_tokens=40, temperature=0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    spec, stats = speculative_generate(
        target, draft, tok, prompt,
        max_new_tokens=40, num_draft_tokens=4, temperature=0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert spec == plain
    assert stats["target_forwards"] < len(plain)
    assert stats["acceptance_rate"] == 1.0


def test_speculative_greedy_with_weak_draft_still_correct():
    tok, target, _ = _tiny_setup(seed=0)

    torch.manual_seed(123)
    draft = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=128,
        use_checkpointing=False, dropout=0.0,
    )

    wrong_token = 17

    def bias_wrong(module, inputs, output):
        output[:, :, :] = -1000.0
        output[:, :, wrong_token] = 1000.0

    draft.fc_out.register_forward_hook(bias_wrong)

    try:
        prompt = build_prompt(tok, "hello number", torch.device("cpu"))

        plain = generate(
            target, tok, prompt,
            max_new_tokens=25, temperature=0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        )

        spec, stats = speculative_generate(
            target, draft, tok, prompt,
            max_new_tokens=25, num_draft_tokens=4, temperature=0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        )

        assert spec == plain
        assert stats["acceptance_rate"] == 0.0
        assert stats["tokens_accepted"] == 0
        assert wrong_token not in spec
    finally:
        draft.fc_out._forward_hooks.clear()


def test_speculative_stochastic_path_runs_and_reports_stats():
    tok, target, draft = _tiny_setup(seed=5)

    prompt = build_prompt(tok, "hello number", torch.device("cpu"))

    spec, stats = speculative_generate(
        target, draft, tok, prompt,
        max_new_tokens=30, num_draft_tokens=4, temperature=1.0,
        top_k=50, top_p=0.9, repetition_penalty=1.2,
    )

    assert all(isinstance(i, int) for i in spec)
    assert len(spec) <= 30
    assert stats["tokens_drafted"] >= 0
    assert 0.0 <= stats["acceptance_rate"] <= 1.0
    assert tok.eos_id not in spec


def test_speculative_stops_on_eos():
    tok, target, draft = _tiny_setup()

    def bias_eos(module, inputs, output):
        output[:, :, tok.eos_id] += 1000.0

    target.fc_out.register_forward_hook(bias_eos)
    draft.fc_out.register_forward_hook(bias_eos)

    try:
        prompt = build_prompt(tok, "hello number", torch.device("cpu"))
        spec, stats = speculative_generate(
            target, draft, tok, prompt,
            max_new_tokens=50, num_draft_tokens=4, temperature=0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        )
        assert spec == []
    finally:
        target.fc_out._forward_hooks.clear()
        draft.fc_out._forward_hooks.clear()


def test_speculative_num_draft_tokens_reduces_target_forwards():
    tok, target, draft = _tiny_setup()

    prompt = build_prompt(tok, "hello number", torch.device("cpu"))

    _, stats_k1 = speculative_generate(
        target, draft, tok, prompt,
        max_new_tokens=40, num_draft_tokens=1, temperature=0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    _, stats_k8 = speculative_generate(
        target, draft, tok, prompt,
        max_new_tokens=40, num_draft_tokens=8, temperature=0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert stats_k8["target_forwards"] < stats_k1["target_forwards"]


if __name__ == "__main__":
    test_multitoken_with_past_is_positionwise_causal()
    test_speculative_rejects_windowed_eviction_regime()
    test_speculative_greedy_matches_plain_generate()
    test_speculative_greedy_with_weak_draft_still_correct()
    test_speculative_stochastic_path_runs_and_reports_stats()
    test_speculative_stops_on_eos()
    test_speculative_num_draft_tokens_reduces_target_forwards()
    print("all tests passed")
