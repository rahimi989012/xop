import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.generation import generate
from gptmodel.model import build_model
from gptmodel.nvme import (
    export_model_to_nvme,
    load_model_from_nvme,
    offload_model_nvme,
)
from gptmodel.quantize import quantize_model

TMPDIR = tempfile.mkdtemp()

CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda") if CUDA else torch.device("cpu")


def _build(seed=31, embed=128, layers=6, device="cpu"):
    torch.manual_seed(seed)
    return build_model(
        vocab_size=1000, pad_id=0, embed_size=embed, num_layers=layers,
        heads=4, kv_heads=2, max_length=128,
        use_checkpointing=False, dropout=0.0, device=device,
    ).eval()


class _Tok:
    eos_id = 999
    pad_id = 0


def test_export_writes_layer_files():
    model = _build(embed=64, layers=3)
    x = torch.randint(1, 1000, (1, 8))
    with torch.no_grad():
        ref, _, _ = model(x)

    out_dir = Path(TMPDIR) / "export_basic"
    export_model_to_nvme(model, out_dir)

    assert (out_dir / "meta.json").exists()
    assert (out_dir / "resident.pt").exists()
    for i in range(3):
        assert (out_dir / f"layer_{i}.pt").exists()

    export_model_to_nvme(model, out_dir)
    with torch.no_grad():
        out, _, _ = model(x)
    assert torch.allclose(out, ref)

    del model


def test_load_model_from_nvme_round_trip():
    model = _build(embed=64, layers=3)
    x = torch.randint(1, 1000, (1, 8))
    with torch.no_grad():
        ref, _, _ = model(x)

    out_dir = Path(TMPDIR) / "roundtrip"
    export_model_to_nvme(model, out_dir)

    loaded = load_model_from_nvme(out_dir, torch.device("cpu"))
    with torch.no_grad():
        out, _, _ = loaded(x)

    assert torch.allclose(out, ref, atol=1e-6)


def test_quantized_nvme_round_trip():
    model = _build(embed=64, layers=2)
    quantize_model(model)
    x = torch.randint(1, 1000, (1, 8))
    with torch.no_grad():
        ref, _, _ = model(x)

    out_dir = Path(TMPDIR) / "roundtrip_q"
    export_model_to_nvme(model, out_dir)

    loaded = load_model_from_nvme(out_dir, torch.device("cpu"))
    with torch.no_grad():
        out, _, _ = loaded(x)

    assert torch.allclose(out, ref, atol=1e-6)


def test_nvme_offloaded_forward_matches_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 1000, (2, 32), device=DEVICE)

    resident = _build(seed=31, device=DEVICE)
    with torch.no_grad():
        ref, _, _ = resident(x)
    del resident
    torch.cuda.empty_cache()

    tiered = _build(seed=31, device="cpu")
    out_dir = Path(TMPDIR) / "tiered"
    export_model_to_nvme(tiered, out_dir)

    offloader = offload_model_nvme(tiered, out_dir, device=DEVICE, prefetch_depth=2)
    assert offloader.active

    for _ in range(3):
        with torch.no_grad():
            out, _, _ = tiered(x)
        assert torch.allclose(out, ref, atol=1e-5)

    assert offloader.stats["layers_staged"] >= len(tiered.blocks)
    offloader.detach()


def test_nvme_offloaded_generation_matches_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    prompt = torch.randint(1, 1000, (1, 10), device=DEVICE)

    resident = _build(seed=31, device=DEVICE)
    ref = generate(
        resident, _Tok(), prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )
    del resident
    torch.cuda.empty_cache()

    tiered = _build(seed=31, device="cpu")
    out_dir = Path(TMPDIR) / "tiered_gen"
    export_model_to_nvme(tiered, out_dir)

    offloader = offload_model_nvme(tiered, out_dir, device=DEVICE, prefetch_depth=2)

    ids = generate(
        tiered, _Tok(), prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert ids == ref
    offloader.detach()


def test_nvme_int8_quantized_forward_matches_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 1000, (1, 24), device=DEVICE)

    resident = _build(seed=31, embed=64, layers=3, device=DEVICE)
    quantize_model(resident)
    with torch.no_grad():
        ref, _, _ = resident(x)
    del resident
    torch.cuda.empty_cache()

    tiered = _build(seed=31, embed=64, layers=3, device="cpu")
    quantize_model(tiered)
    out_dir = Path(TMPDIR) / "tiered_int8"
    export_model_to_nvme(tiered, out_dir)

    offloader = offload_model_nvme(tiered, out_dir, device=DEVICE, prefetch_depth=1)
    with torch.no_grad():
        out, _, _ = tiered(x)
    assert torch.allclose(out, ref, atol=1e-4)
    offloader.detach()


def test_nvme_wraparound_window_stays_correct():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    model = _build(seed=31, embed=64, layers=3, device="cpu")
    out_dir = Path(TMPDIR) / "tiered_wrap"
    export_model_to_nvme(model, out_dir)

    offloader = offload_model_nvme(model, out_dir, device=DEVICE, prefetch_depth=3)

    x = torch.randint(1, 1000, (1, 16), device=DEVICE)

    resident = _build(seed=31, embed=64, layers=3, device=DEVICE)
    with torch.no_grad():
        ref, _, _ = resident(x)
    del resident
    torch.cuda.empty_cache()

    with torch.no_grad():
        for _ in range(4):
            out, _, _ = model(x)
            assert torch.allclose(out, ref, atol=1e-5)

    offloader.detach()


def test_nvme_detach_parks_and_reattaches():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    model = _build(seed=31, embed=64, layers=3, device="cpu")
    out_dir = Path(TMPDIR) / "tiered_detach"
    export_model_to_nvme(model, out_dir)

    offloader = offload_model_nvme(model, out_dir, device=DEVICE, prefetch_depth=1)
    x = torch.randint(1, 1000, (1, 8), device=DEVICE)
    with torch.no_grad():
        model(x)

    offloader.detach()
    assert not offloader.active
    assert all(
        p.data.device.type == "cpu" for p in model.blocks.parameters()
    )

    offloader2 = offload_model_nvme(model, out_dir, device=DEVICE, prefetch_depth=1)
    with torch.no_grad():
        model(x)
    offloader2.detach()


if __name__ == "__main__":
    test_export_writes_layer_files()
    test_load_model_from_nvme_round_trip()
    test_quantized_nvme_round_trip()
    test_nvme_offloaded_forward_matches_resident()
    test_nvme_offloaded_generation_matches_resident()
    test_nvme_int8_quantized_forward_matches_resident()
    test_nvme_wraparound_window_stays_correct()
    test_nvme_detach_parks_and_reattaches()
    print("all tests passed")
