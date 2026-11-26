import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.checkpoint import load_gpt_model, save_checkpoint
from gptmodel.model import RotaryEmbedding, build_model

TMPDIR = tempfile.mkdtemp()

YARN = {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 256}


def test_yarn_leaves_high_frequency_rotations_unscaled():
    plain = RotaryEmbedding(64)
    yarn = RotaryEmbedding(64, rope_scaling=YARN)

    ratio = yarn.inv_freq / plain.inv_freq

    assert abs(ratio[0].item() - 1.0) < 1e-6
    assert torch.allclose(ratio[-4:], torch.full((4,), 0.25), atol=1e-6)
    assert ((ratio >= 0.25 - 1e-6) & (ratio <= 1.0 + 1e-6)).all()


def test_yarn_factor_one_is_noop():
    plain = RotaryEmbedding(64)
    yarn = RotaryEmbedding(64, rope_scaling={"type": "yarn", "factor": 1.0, "original_max_position_embeddings": 256})

    assert torch.allclose(yarn.inv_freq, plain.inv_freq)
    assert yarn.mscale == 1.0

    cos_p, sin_p = plain.get_cos_sin(32, torch.device("cpu"))
    cos_y, sin_y = yarn.get_cos_sin(32, torch.device("cpu"))
    assert torch.allclose(cos_y, cos_p)
    assert torch.allclose(sin_y, sin_p)


def test_yarn_attention_temperature_scaling():
    import math

    yarn = RotaryEmbedding(64, rope_scaling=YARN)

    assert abs(yarn.mscale - (0.1 * math.log(4.0) + 1.0)) < 1e-9

    t = torch.arange(16).float()
    freqs = torch.outer(t, yarn.inv_freq)
    cos, sin = yarn.get_cos_sin(16, torch.device("cpu"))
    assert torch.allclose(cos, torch.cos(freqs) * yarn.mscale)
    assert torch.allclose(sin, torch.sin(freqs) * yarn.mscale)


def test_yarn_model_forward_beyond_original_context():
    torch.manual_seed(29)

    model = build_model(
        vocab_size=100, pad_id=0, embed_size=64, num_layers=2,
        heads=4, kv_heads=2, max_length=512, use_checkpointing=False,
        dropout=0.0, rope_scaling=YARN,
    ).eval()

    x = torch.randint(1, 100, (1, 200))
    logits, _, _ = model(x)
    assert logits.shape == (1, 200, 100)

    x_short = x[:, :50]
    logits_short, _, _ = model(x_short)
    diff = (logits[:, :50, :] - logits_short).abs().max().item()
    assert diff < 1e-5
    assert torch.allclose(logits[:, :50, :], logits_short, atol=1e-5, rtol=1e-4)


def test_yarn_survives_checkpoint_round_trip():
    model = build_model(
        vocab_size=100, pad_id=0, embed_size=64, num_layers=2,
        heads=4, kv_heads=2, max_length=512, use_checkpointing=False,
        dropout=0.0, rope_scaling=YARN,
    ).eval()

    path = f"{TMPDIR}/yarn_ckpt.pt"
    save_checkpoint(model, path)
    reloaded = load_gpt_model(path, torch.device("cpu"))

    assert reloaded.rope_scaling == YARN

    x = torch.randint(1, 100, (1, 100))
    out1, _, _ = model(x)
    out2, _, _ = reloaded(x)
    assert torch.allclose(out1, out2)


def test_rope_scaling_defaults_unchanged():
    model = build_model(
        vocab_size=100, pad_id=0, embed_size=64, num_layers=1,
        heads=4, kv_heads=2, max_length=64, use_checkpointing=False,
        dropout=0.0,
    ).eval()

    assert model.rope_scaling is None
    assert model.blocks[0].self_attention.rope.mscale == 1.0

    x = torch.randint(1, 100, (1, 20))
    logits, _, _ = model(x)
    assert logits.shape == (1, 20, 100)


if __name__ == "__main__":
    test_yarn_leaves_high_frequency_rotations_unscaled()
    test_yarn_factor_one_is_noop()
    test_yarn_attention_temperature_scaling()
    test_yarn_model_forward_beyond_original_context()
    test_yarn_survives_checkpoint_round_trip()
    test_rope_scaling_defaults_unchanged()
    print("all tests passed")
