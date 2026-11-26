import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gptmodel.tokenizer import BYTE_OFFSET, Tokenizer

TMPDIR = tempfile.mkdtemp()


def _reference_bpe(text, vocab_size):
    import re
    from collections import Counter

    word_re = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
    base = ["<pad>", "<unk>", "<s>", "</s>", "<sep>", "<user>", "</user>",
            "<assistant>", "</assistant>"]
    bytes_tokens = [f"<0x{i:02X}>" for i in range(256)]

    word_counts = Counter(word_re.findall(text))
    vocab = base + bytes_tokens
    alphabet = set()
    for w in word_counts:
        alphabet.update(w)
    known = set(vocab)
    vocab.extend(ch for ch in sorted(alphabet) if ch not in known)

    symbols = {w: list(w) for w in word_counts}
    merges = []
    target = max(vocab_size, len(vocab))

    while len(vocab) < target:
        pc = Counter()
        for w, f in word_counts.items():
            parts = symbols[w]
            for i in range(len(parts) - 1):
                pc[(parts[i], parts[i + 1])] += f
        if not pc:
            break
        best = max(pc.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if pc[best] < 2:
            break
        merges.append(best)
        vocab.append(best[0] + best[1])
        for w in word_counts:
            parts = symbols[w]
            if len(parts) < 2:
                continue
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            symbols[w] = merged

    return vocab, merges


def test_incremental_trainer_matches_reference_bpe_exactly():
    import random

    random.seed(7)
    corpora = [
        " ".join(random.choices([f"tok{i}" for i in range(300)] +
                                 ["def", "class", "return", "the"], k=3000)),
        "hello world " * 200 + "café naïve 中文 🚀 pythagoras",
        "ab cd ef ab cd ef " * 100,
        "abab abab abab " * 50 + "x",
        "".join(random.choices("abcdef ", k=4000)),
        "".join(random.choices("ab ", k=2000)),
    ]

    for ci, text in enumerate(corpora):
        cp = f"{TMPDIR}/eq{ci}.txt"
        with open(cp, "w", encoding="utf-8") as f:
            f.write(text)
        tok = Tokenizer.train(cp, f"{TMPDIR}/eq_tok{ci}", vocab_size=400, force=True)
        ref_vocab, ref_merges = _reference_bpe(text, 400)
        assert tok.vocab == ref_vocab, f"corpus {ci}: vocab diverged"
        assert tok.merges == [tuple(m) for m in ref_merges], f"corpus {ci}: merges diverged"


def test_training_speeds_scale_with_vocab_size():
    import random

    random.seed(11)
    words = [f"tok{i}" for i in range(2000)] + ["def", "class", "return", "the"]
    corpus = " ".join(random.choices(words, k=60000))
    cp = f"{TMPDIR}/speed.txt"
    with open(cp, "w", encoding="utf-8") as f:
        f.write(corpus)

    t0 = time.time()
    Tokenizer.train(cp, f"{TMPDIR}/sp_speed_small", vocab_size=1000, force=True)
    small = time.time() - t0

    t0 = time.time()
    Tokenizer.train(cp, f"{TMPDIR}/sp_speed_big", vocab_size=8000, force=True)
    big = time.time() - t0

    assert big < max(small * 12, small + 20), (
        f"vocab 8000 took {big:.1f}s vs vocab 1000 {small:.1f}s - superlinear regression"
    )


# keep BYTE_OFFSET import used
_ = BYTE_OFFSET


def _train(vocab_size=400):
    corpus = f"{TMPDIR}/bf_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for i in range(200):
            f.write(
                f"<user>hello number {i} how are you today</user>"
                f"<assistant>hi there {i} I am fine thanks</assistant>\n"
            )
    return Tokenizer.train(corpus, f"{TMPDIR}/bf_tok", vocab_size=vocab_size)


def test_byte_fallback_covers_any_unicode_text():
    tok = _train()

    text = "héllo 世界 🚀 déjà-vu naïve café"
    ids = tok.encode(text, add_sos_eos=False)
    assert tok.decode(ids, skip_special=False) == text


def test_unknown_characters_fall_back_to_byte_tokens():
    tok = _train()

    ids = tok.encode("λ", add_sos_eos=False)

    assert ids == [BYTE_OFFSET + 0xCE, BYTE_OFFSET + 0xBB]


def test_byte_tokens_present_in_vocab():
    tok = _train()

    for i in range(256):
        assert tok.piece_to_id[f"<0x{i:02X}>"] == BYTE_OFFSET + i

    assert tok.decode([BYTE_OFFSET + 0x41, BYTE_OFFSET + 0x42, BYTE_OFFSET + 0x43]) == "ABC"


def test_special_symbols_are_single_tokens():
    tok = _train()

    text = "<user>hi</user><assistant>ok</assistant>"
    ids = tok.encode(text, add_sos_eos=False)

    assert ids[0] == tok.user_start_id
    assert tok.user_end_id in ids
    assert tok.assistant_start_id in ids
    assert tok.assistant_end_id in ids
    assert ids.count(tok.user_start_id) == 1
    assert ids.count(tok.assistant_end_id) == 1
    assert tok.decode(ids, skip_special=False) == text
    assert tok.decode(ids) == "hiok"


def test_round_trip_after_reload():
    tok = _train()

    reloaded = Tokenizer.load(f"{TMPDIR}/bf_tok.model")

    for text in [
        "hello number 42",
        "<user>hello</user>",
        "mixed 你好 content",
        "  spaces\tand\nnewlines  ",
    ]:
        assert reloaded.encode(text, add_sos_eos=False) == tok.encode(text, add_sos_eos=False)
        assert reloaded.decode(tok.encode(text, add_sos_eos=False), skip_special=False) == text


def test_no_unk_emitted_for_arbitrary_text():
    tok = _train()

    ids = tok.encode("random བོད་སྐད་ text ✨", add_sos_eos=False)
    assert tok.unk_id not in ids


def test_bpe_merges_compress_repeated_corpus():
    tok = _train()

    ids = tok.encode("hello number", add_sos_eos=False)
    assert len(ids) < len("hello number")
    assert len(tok.encode("hello hello hello hello", add_sos_eos=False)) < 4 * 3


if __name__ == "__main__":
    test_incremental_trainer_matches_reference_bpe_exactly()
    test_training_speeds_scale_with_vocab_size()
    test_byte_fallback_covers_any_unicode_text()
    test_unknown_characters_fall_back_to_byte_tokens()
    test_byte_tokens_present_in_vocab()
    test_special_symbols_are_single_tokens()
    test_round_trip_after_reload()
    test_no_unk_emitted_for_arbitrary_text()
    test_bpe_merges_compress_repeated_corpus()
    print("all tests passed")
