import sys
import tempfile
from pathlib import Path

TMPDIR = tempfile.mkdtemp()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.checkpoint import (
    load_gpt_model,
    load_gpt_model_safetensors,
    save_checkpoint,
    save_model_safetensors,
)
from gptmodel.data import build_dataloaders
from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer, format_chat


class _FakeHFDataset(list):
    def select(self, rng):
        return _FakeHFDataset([self[i] for i in rng])


def _train_tiny_tokenizer(path_prefix, n=200, vocab_size=300):
    corpus = f"{TMPDIR}/{path_prefix}_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(f"<user>hello number {i}</user><assistant>hi there {i}</assistant>\n")
    return Tokenizer.train(corpus, f"{TMPDIR}/{path_prefix}_sp", vocab_size=vocab_size)


def test_tokenizer_train_load_encode_decode_round_trip():
    tok = _train_tiny_tokenizer("t1")

    text = "<user>hello number 5</user><assistant>hi there 5</assistant>"
    ids = tok.encode(text, add_sos_eos=True)
    assert ids[0] == tok.sos_id
    assert ids[-1] == tok.eos_id

    decoded = tok.decode(ids, skip_special=True)
    assert isinstance(decoded, str)

    reloaded = Tokenizer.load(f"{TMPDIR}/t1_sp.model")
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(text) == tok.encode(text)


def test_format_chat():
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello!"}]
    assert format_chat(msgs) == "User: hi\nAssistant: hello!"


def test_dataloaders_produce_correctly_masked_batches():
    tok = _train_tiny_tokenizer("t2")

    train = _FakeHFDataset([
        {"messages": [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]}
        for i in range(100)
    ])
    test = _FakeHFDataset(train[:5])

    train_loader, val_loader, test_loader = build_dataloaders(train, test, tok, max_seq_len=32, batch_size=4, val_fraction=0.1, bucket_size=20)

    inputs, labels = next(iter(train_loader))
    assert inputs.shape == labels.shape

    pad_positions = inputs == tok.pad_id
    assert (labels[pad_positions] == -100).all()

    n_train = sum(len(b[0]) for b in train_loader)
    n_val = sum(len(b[0]) for b in val_loader)
    assert n_train + n_val == 100


def test_pickle_checkpoint_round_trip_dense_and_moe():
    device = torch.device("cpu")
    x = torch.randint(1, 50, (1, 10))

    dense = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, use_checkpointing=False, window_size=3, sink_tokens=1, device=device)
    dense.eval()
    save_checkpoint(dense, f"{TMPDIR}/dense_ckpt.pt")
    reloaded = load_gpt_model(f"{TMPDIR}/dense_ckpt.pt", device)
    out1, _, _ = dense(x)
    out2, _, _ = reloaded(x)
    assert torch.allclose(out1, out2)

    moe = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, use_checkpointing=False, use_moe=True, device=device)
    moe.eval()
    save_checkpoint(moe, f"{TMPDIR}/moe_ckpt.pt")
    reloaded_moe = load_gpt_model(f"{TMPDIR}/moe_ckpt.pt", device)
    out3, _, _ = moe(x)
    out4, _, _ = reloaded_moe(x)
    assert torch.allclose(out3, out4)


def test_safetensors_round_trip_preserves_tied_weights():
    device = torch.device("cpu")
    x = torch.randint(1, 50, (1, 10))

    model = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, use_checkpointing=False, device=device)
    model.eval()

    save_model_safetensors(model, f"{TMPDIR}/st_ckpt.safetensors")
    reloaded = load_gpt_model_safetensors(f"{TMPDIR}/st_ckpt.safetensors", device)

    out1, _, _ = model(x)
    out2, _, _ = reloaded(x)
    assert torch.allclose(out1, out2)
    assert reloaded.fc_out.weight.data_ptr() == reloaded.token_embedding.weight.data_ptr()


if __name__ == "__main__":
    test_tokenizer_train_load_encode_decode_round_trip()
    test_format_chat()
    test_dataloaders_produce_correctly_masked_batches()
    test_pickle_checkpoint_round_trip_dense_and_moe()
    test_safetensors_round_trip_preserves_tied_weights()
    print("all tests passed")
