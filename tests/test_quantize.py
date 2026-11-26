import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.generation import generate, speculative_generate
from gptmodel.model import build_model
from gptmodel.quantize import (
    QuantizedLinear,
    block_parameter_bytes,
    dequantize_model,
    load_quantized_model,
    quantization_error,
    quantize_model,
    save_quantized,
)

TMPDIR = tempfile.mkdtemp()


def _build(seed=11, device="cpu"):
    torch.manual_seed(seed)
    return build_model(
        vocab_size=200, pad_id=0, embed_size=64, num_layers=3,
        heads=4, kv_heads=2, max_length=128,
        use_checkpointing=False, dropout=0.0, device=device,
    ).eval()


def test_quantize_reduces_block_weight_bytes():
    model = _build()
    before = block_parameter_bytes(model)
    quantize_model(model)
    after = block_parameter_bytes(model)
    assert after < before * 0.4
    assert after > before * 0.2


def test_quantization_error_is_bounded_by_scale():
    model = _build()
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    quantize_model(model)

    stats = quantization_error(model, reference)
    assert stats["tensors_checked"] > 0

    state = model.state_dict()
    worst_scale = max(
        state[k].float().max().item()
        for k in state
        if k.endswith("scale")
    )
    assert stats["max_abs_error"] <= worst_scale * 0.5 + 1e-8
    assert stats["max_frobenius_rel"] < 0.01


def test_quantized_forward_stays_close_to_full_precision():
    model = _build()
    x = torch.randint(1, 200, (1, 24))

    with torch.no_grad():
        ref_logits, _, _ = model(x)
        quantize_model(model)
        q_logits, _, _ = model(x)

    ref = ref_logits[0].float()
    q = q_logits[0].float()

    cos = torch.nn.functional.cosine_similarity(
        ref.flatten().unsqueeze(0), q.flatten().unsqueeze(0)
    ).item()
    assert cos > 0.999

    rel = (ref - q).abs().max().item() / ref.abs().max().item()
    assert rel < 0.05


def test_dequantize_restores_runnable_linear_model():
    model = _build()
    x = torch.randint(1, 200, (1, 16))

    with torch.no_grad():
        ref_logits, _, _ = model(x)
        quantize_model(model)
        dequantize_model(model)
        dq_logits, _, _ = model(x)

    assert not any(
        isinstance(m, QuantizedLinear) for m in model.blocks.modules()
    )
    assert torch.allclose(dq_logits, ref_logits, atol=ref_logits.abs().max().item() * 0.05)


def test_quantized_checkpoint_round_trip():
    model = _build()
    quantize_model(model)
    x = torch.randint(1, 200, (1, 16))

    path = f"{TMPDIR}/quant.pt"
    save_quantized(model, path)
    loaded = load_quantized_model(path, torch.device("cpu"))

    with torch.no_grad():
        out1, _, _ = model(x)
        out2, _, _ = loaded(x)

    assert torch.allclose(out1, out2)
    assert any(isinstance(m, QuantizedLinear) for m in loaded.blocks.modules())


def test_quantized_model_supports_generation_and_speculation():
    torch.manual_seed(11)
    target = _build(seed=11)
    draft = _build(seed=11)
    quantize_model(target)
    quantize_model(draft)

    prompt = torch.randint(1, 200, (1, 8))

    ids = generate(target, _Tok(), prompt, max_new_tokens=10, temperature=0.0,
                   top_k=None, top_p=None, min_p=None, repetition_penalty=1.0)
    assert all(isinstance(i, int) for i in ids)

    spec, stats = speculative_generate(
        target, draft, _Tok(), prompt,
        max_new_tokens=10, num_draft_tokens=4, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    assert spec == ids


def test_quantized_forward_on_gpu():
    if not torch.cuda.is_available():
        print("skipped: no CUDA device")
        return
    device = torch.device("cuda")
    model = _build(seed=5, device=device)
    quantize_model(model)

    x = torch.randint(1, 200, (1, 16), device=device)
    with torch.no_grad():
        logits, _, _ = model(x)
    assert logits.shape == (1, 16, 200)
    assert logits.device.type == "cuda"


class _Tok:
    eos_id = 199
    pad_id = 0


if __name__ == "__main__":
    test_quantize_reduces_block_weight_bytes()
    test_quantization_error_is_bounded_by_scale()
    test_quantized_forward_stays_close_to_full_precision()
    test_dequantize_restores_runnable_linear_model()
    test_quantized_checkpoint_round_trip()
    test_quantized_model_supports_generation_and_speculation()
    test_quantized_forward_on_gpu()
    print("all tests passed")
