import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.generation import build_prompt, generate
from gptmodel.model import build_model
from gptmodel.prefix_cache import PrefixedGenerator, predict_with_cache
from gptmodel.tokenizer import Tokenizer

TMPDIR = tempfile.mkdtemp()

CUDA = torch.cuda.is_available()


def _setup(seed=13, device="cpu"):
    torch.manual_seed(seed)

    corpus = f"{TMPDIR}/pc_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for i in range(150):
            f.write(f"hello number {i} the quick brown fox jumps {i}\n")

    tok = Tokenizer.train(corpus, f"{TMPDIR}/pc_tok", vocab_size=400)

    model = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=3, heads=4, kv_heads=2, max_length=256,
        use_checkpointing=False, dropout=0.0, device=device,
    ).eval()

    return tok, model


def test_cached_generation_is_bit_exact():
    tok, model = _setup()

    class Tok:
        eos_id = tok.eos_id
        pad_id = tok.pad_id

    prompt = build_prompt(tok, "hello number the quick brown fox jumps over the lazy dog again and again", torch.device("cpu"))

    ref = generate(
        model, Tok(), prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    gen = PrefixedGenerator(model, tok, page_size=8)

    first = gen.generate(
        prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    assert first == ref

    second = gen.generate(
        prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    assert second == ref
    assert gen.cache.stats["token_hits"] > 0


def test_partial_prefix_hit_only_computes_suffix():
    tok, model = _setup()

    gen = PrefixedGenerator(model, tok, page_size=8)

    base = "hello number the quick brown fox jumps over"
    suffix_a = " the lazy dog"
    suffix_b = " a sleepy cat"

    pa = build_prompt(tok, base + suffix_a, torch.device("cpu"))
    pb = build_prompt(tok, base + suffix_b, torch.device("cpu"))

    gen.generate(
        pa, max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    before_hits = gen.cache.stats["token_hits"]
    gen.generate(
        pb, max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    after_hits = gen.cache.stats["token_hits"]

    assert after_hits - before_hits >= 8

    ref_a = generate(
        model, tok, pa, max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    ref_b = generate(
        model, tok, pb, max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert gen.generate(
        pa, max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    ) == ref_a
    assert gen.generate(
        pb, max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    ) == ref_b


def test_cache_pages_live_on_cpu():
    tok, model = _setup()

    gen = PrefixedGenerator(model, tok, page_size=8)
    prompt = build_prompt(tok, "hello number the quick brown fox jumps over the lazy dog once more", torch.device("cpu"))

    gen.generate(
        prompt, max_new_tokens=3, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert gen.cache.num_pages > 0
    for page in gen.cache.cache_pages():
        for layer in range(gen.cache.num_layers):
            assert page["keys"][layer].device.type == "cpu"
            assert page["values"][layer].device.type == "cpu"


def test_max_pages_eviction_keeps_correctness():
    tok, model = _setup()

    gen = PrefixedGenerator(model, tok, page_size=8, max_pages=2)

    class Tok:
        eos_id = tok.eos_id
        pad_id = tok.pad_id

    prompts = [
        build_prompt(tok, f"hello number {i} the quick brown fox {i}", torch.device("cpu"))
        for i in range(4)
    ]

    for p in prompts:
        gen.generate(
            p, max_new_tokens=3, temperature=0.0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        )

    assert gen.cache.num_pages <= 2
    assert gen.cache.stats["pages_evicted"] > 0

    for p in prompts:
        ref = generate(
            model, Tok(), p, max_new_tokens=3, temperature=0.0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        )
        assert gen.generate(
            p, max_new_tokens=3, temperature=0.0,
            top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
        ) == ref


def test_windowed_model_rejected():
    tok, _ = _setup()

    windowed = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=128,
        use_checkpointing=False, dropout=0.0, window_size=16,
    )

    try:
        PrefixedGenerator(windowed, tok)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_predict_with_cache_round_trip():
    tok, model = _setup()

    out = predict_with_cache(
        model, tok, "hello number", torch.device("cpu"),
        max_new_tokens=5, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    assert isinstance(out, str)


def test_prefix_cache_on_gpu():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    device = torch.device("cuda")
    tok, model = _setup(device=device)

    class Tok:
        eos_id = tok.eos_id
        pad_id = tok.pad_id

    prompt = build_prompt(tok, "hello number the quick brown fox jumps over the lazy dog again", device)

    ref = generate(
        model, Tok(), prompt, max_new_tokens=16, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    gen = PrefixedGenerator(model, tok, page_size=8)
    assert gen.generate(
        prompt, max_new_tokens=16, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    ) == ref
    assert gen.generate(
        prompt, max_new_tokens=16, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    ) == ref


if __name__ == "__main__":
    test_cached_generation_is_bit_exact()
    test_partial_prefix_hit_only_computes_suffix()
    test_cache_pages_live_on_cpu()
    test_max_pages_eviction_keeps_correctness()
    test_windowed_model_rejected()
    test_predict_with_cache_round_trip()
    test_prefix_cache_on_gpu()
    print("all tests passed")
