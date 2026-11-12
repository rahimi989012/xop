import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from myagent.models import LocalGPTProvider

TMPDIR = tempfile.mkdtemp()


def _train_tokenizer():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gptpkg"))

    from gptmodel.tokenizer import Tokenizer

    corpus = f"{TMPDIR}/provider_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for i in range(150):
            f.write(f"<user>hello number {i}</user><assistant>hi there {i}</assistant>\n")

    return Tokenizer.train(corpus, f"{TMPDIR}/sp", vocab_size=350)


def _save_model(vocab_size, pad_id, path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gptpkg"))

    from gptmodel.checkpoint import save_checkpoint
    from gptmodel.model import build_model

    torch.manual_seed(0)
    model = build_model(
        vocab_size=vocab_size, pad_id=pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=64,
        use_checkpointing=False, dropout=0.0,
    )
    save_checkpoint(model, path)
    return model


def test_local_provider_generate_and_chat():
    tok = _train_tokenizer()
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/model.pt")

    provider = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        max_new_tokens=8,
        temperature=0.0,
    )

    assert provider.tokenizer.vocab_size == tok.vocab_size

    out = provider.generate("hello number")
    assert isinstance(out, str)

    chat_out = provider.chat([{"role": "user", "content": "hello number"}])
    assert isinstance(chat_out, str)
    assert chat_out == provider.chat([{"role": "user", "content": "hello number"}])


def test_local_provider_speculative_path():
    tok = _train_tokenizer()
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/model.pt")
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/draft.pt")

    provider = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        draft_checkpoint_path=f"{TMPDIR}/draft.pt",
        max_new_tokens=8,
        temperature=0.0,
    )

    assert provider.draft_model is not None

    out = provider.chat([{"role": "user", "content": "hello number"}])
    assert isinstance(out, str)

    plain = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        max_new_tokens=8,
        temperature=0.0,
    )
    assert out == plain.chat([{"role": "user", "content": "hello number"}])


def test_local_provider_prefix_cache_is_transparent():
    tok = _train_tokenizer()
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/model.pt")

    cached = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        max_new_tokens=8,
        temperature=0.0,
        use_prefix_cache=True,
    )
    uncached = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        max_new_tokens=8,
        temperature=0.0,
        use_prefix_cache=False,
    )

    msg = "hello number this is a longer shared prompt for the cache"
    out1 = cached.chat([{"role": "user", "content": msg}])
    out2 = cached.chat([{"role": "user", "content": msg}])

    assert out1 == out2
    assert out1 == uncached.chat([{"role": "user", "content": msg}])
    assert cached._prefix_generator.cache.stats["token_hits"] > 0


def test_local_provider_quantized_checkpoint():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gptpkg"))

    from gptmodel.model import build_model
    from gptmodel.quantize import quantize_model, save_quantized

    tok = _train_tokenizer()

    torch.manual_seed(0)
    model = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=64,
        use_checkpointing=False, dropout=0.0,
    )
    quantize_model(model)
    save_quantized(model, f"{TMPDIR}/qmodel.pt")

    provider = LocalGPTProvider(
        f"{TMPDIR}/qmodel.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        max_new_tokens=8,
        temperature=0.0,
        quantized=True,
    )

    out = provider.chat([{"role": "user", "content": "hello number"}])
    assert isinstance(out, str)


def test_local_provider_offload_on_gpu():
    if not torch.cuda.is_available():
        print("skipped: no CUDA device")
        return

    tok = _train_tokenizer()
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/model.pt")

    device = torch.device("cuda")

    resident = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        device=device,
        max_new_tokens=8,
        temperature=0.0,
        use_prefix_cache=False,
    )

    offloaded = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        device=device,
        max_new_tokens=8,
        temperature=0.0,
        offload=True,
        prefetch_depth=2,
        use_prefix_cache=False,
    )

    msg = "hello number"
    assert offloaded.chat([{"role": "user", "content": msg}]) == resident.chat(
        [{"role": "user", "content": msg}]
    )


def test_local_provider_expert_offload_on_gpu():
    if not torch.cuda.is_available():
        print("skipped: no CUDA device")
        return

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gptpkg"))

    from gptmodel.checkpoint import save_checkpoint
    from gptmodel.model import build_model

    tok = _train_tokenizer()

    torch.manual_seed(4)
    moe = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64,
        num_layers=2, heads=4, kv_heads=2, max_length=64,
        use_checkpointing=False, dropout=0.0,
        use_moe=True, num_experts=4, moe_top_k=2,
    ).eval()
    save_checkpoint(moe, f"{TMPDIR}/moe_model.pt")

    device = torch.device("cuda")

    resident = LocalGPTProvider(
        f"{TMPDIR}/moe_model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        device=device,
        max_new_tokens=8,
        temperature=0.0,
        use_prefix_cache=False,
    )

    offloaded = LocalGPTProvider(
        f"{TMPDIR}/moe_model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        device=device,
        max_new_tokens=8,
        temperature=0.0,
        expert_offload=True,
        offload=True,
        prefetch_depth=1,
        use_prefix_cache=False,
    )

    assert offloaded.expert_offloader is not None
    assert offloaded.expert_offloader.active
    assert offloaded.layer_offloader is not None
    assert offloaded.layer_offloader.active

    msg = "hello number"
    assert offloaded.chat([{"role": "user", "content": msg}]) == resident.chat(
        [{"role": "user", "content": msg}]
    )


def test_local_provider_nvme_on_gpu():
    if not torch.cuda.is_available():
        print("skipped: no CUDA device")
        return

    tok = _train_tokenizer()
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/model.pt")

    device = torch.device("cuda")
    nvme_dir = f"{TMPDIR}/nvme_export"

    resident = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        device=device,
        max_new_tokens=8,
        temperature=0.0,
        use_prefix_cache=False,
    )

    tiered = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        device=device,
        max_new_tokens=8,
        temperature=0.0,
        nvme_dir=nvme_dir,
        prefetch_depth=2,
        use_prefix_cache=False,
    )

    assert tiered.nvme_offloader is not None
    assert tiered.nvme_offloader.active
    assert (Path(nvme_dir) / "meta.json").exists()

    msg = "hello number"
    assert tiered.chat([{"role": "user", "content": msg}]) == resident.chat(
        [{"role": "user", "content": msg}]
    )


def test_local_provider_grammar_mask_keeps_output_parseable():
    import json

    from myagent.grammar import decision_schema
    from myagent.jsonconstrain import JsonPrefixMachine

    tok = _train_tokenizer()
    _save_model(tok.vocab_size, tok.pad_id, f"{TMPDIR}/model.pt")

    provider = LocalGPTProvider(
        f"{TMPDIR}/model.pt",
        tokenizer_model_path=f"{TMPDIR}/sp.model",
        max_new_tokens=32,
        temperature=0.0,
        use_prefix_cache=False,
    )

    schema = decision_schema(["read_file", "write_file"])
    provider.install_grammar(schema)
    machine = JsonPrefixMachine(schema)

    out = provider.generate("x")
    assert out, "the mask left the model with nothing to say"
    assert machine.accepts(out.encode()), f"masked output left the grammar: {out!r}"

    state = machine.feed(machine.initial(), out.encode())
    if machine.complete(state):
        doc = json.loads(out)
        assert doc["type"] in ("tool", "tools", "final"), doc
        if doc["type"] == "tool":
            assert doc["tool"] in ("read_file", "write_file"), doc


if __name__ == "__main__":
    test_local_provider_generate_and_chat()
    test_local_provider_speculative_path()
    test_local_provider_prefix_cache_is_transparent()
    test_local_provider_quantized_checkpoint()
    test_local_provider_grammar_mask_keeps_output_parseable()
    test_local_provider_offload_on_gpu()
    test_local_provider_expert_offload_on_gpu()
    test_local_provider_nvme_on_gpu()
    print("all tests passed")
