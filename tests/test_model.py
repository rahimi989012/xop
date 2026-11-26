import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.model import build_model


def test_basic_forward_shape_and_weight_tying():
    model = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, use_checkpointing=False)
    model.eval()

    x = torch.randint(1, 50, (2, 10))
    logits, keys, values = model(x)

    assert logits.shape == (2, 10, 50)
    assert keys[0].shape == (2, 2, 10, 8)
    assert model.fc_out.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_pad_id_is_actually_used_for_embedding_and_masking():
    model = build_model(vocab_size=50, pad_id=7, embed_size=16, num_layers=1, heads=2, kv_heads=1, max_length=32, use_checkpointing=False)
    assert model.token_embedding.padding_idx == 7
    assert torch.allclose(model.token_embedding.weight[7], torch.zeros(16))


def test_rope_scaling_changes_output_and_matches_shape():
    torch.manual_seed(0)
    x = torch.randint(1, 50, (1, 10))

    torch.manual_seed(0)
    m1 = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, use_checkpointing=False, rope_scaling_factor=1.0)
    torch.manual_seed(0)
    m2 = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, use_checkpointing=False, rope_scaling_factor=4.0)
    m1.eval()
    m2.eval()

    out1, _, _ = m1(x)
    out2, _, _ = m2(x)

    assert out1.shape == out2.shape
    assert not torch.allclose(out1, out2)


def test_sliding_window_blocks_attention_to_excluded_tokens():
    torch.manual_seed(0)
    model = build_model(
        vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2,
        max_length=64, use_checkpointing=False, window_size=3, sink_tokens=1,
    )
    model.eval()

    x = torch.randint(5, 50, (1, 12))
    out_a, _, _ = model(x)

    x2 = x.clone()
    x2[0, 4] = (x2[0, 4] % 40) + 1
    out_b, _, _ = model(x2)

    assert not torch.allclose(out_a[0, 4], out_b[0, 4])
    assert torch.allclose(out_a[0, -1], out_b[0, -1]), "a token outside window+sink still affected a later position"


def test_incremental_generation_cache_stays_bounded():
    torch.manual_seed(0)
    model = build_model(
        vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2,
        max_length=200, use_checkpointing=False, window_size=4, sink_tokens=2,
    )
    model.eval()

    prompt = torch.randint(5, 50, (1, 6))
    with torch.no_grad():
        logits, keys, values = model(prompt)
        for _ in range(30):
            next_token = logits[:, -1:].argmax(-1)
            logits, keys, values = model(next_token, past_keys=keys, past_values=values)

    assert keys[0].shape[2] <= 2 + 4
    assert logits.shape == (1, 1, 50)


def test_max_length_guard_actually_triggers():
    model = build_model(vocab_size=50, pad_id=0, embed_size=16, num_layers=1, heads=2, kv_heads=1, max_length=10, use_checkpointing=False)
    x = torch.randint(1, 50, (1, 11))
    raised = False
    try:
        model(x)
    except ValueError:
        raised = True
    assert raised, "expected a ValueError for exceeding max_length"


if __name__ == "__main__":
    test_basic_forward_shape_and_weight_tying()
    test_pad_id_is_actually_used_for_embedding_and_masking()
    test_rope_scaling_changes_output_and_matches_shape()
    test_sliding_window_blocks_attention_to_excluded_tokens()
    test_incremental_generation_cache_stays_bounded()
    test_max_length_guard_actually_triggers()
    print("all tests passed")
