import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.generation import generate, speculative_generate
from gptmodel.model import build_model
from gptmodel.offload import LayerwiseOffloader, offload_model, plan_prefetch
from gptmodel.quantize import quantize_model

TMPDIR = tempfile.mkdtemp()

CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda") if CUDA else torch.device("cpu")


def _build(seed=9, embed=256, layers=8, vocab=2000, device="cpu"):
    torch.manual_seed(seed)
    return build_model(
        vocab_size=vocab, pad_id=0, embed_size=embed, num_layers=layers,
        heads=8, kv_heads=4, max_length=256,
        use_checkpointing=False, dropout=0.0, device=device,
    ).eval()


def test_plan_prefetch_math():
    assert plan_prefetch(1.0, 1.0, 1000, 10000, 10) == (1, 8)
    assert plan_prefetch(3.0, 1.0, 1000, 10000, 10) == (3, 6)
    assert plan_prefetch(0.5, 1.0, 1000, 10000, 10) == (1, 8)
    assert plan_prefetch(1.0, 1.0, 1000, 3000, 10) == (1, 1)
    assert plan_prefetch(1.0, 1.0, 1000, 2500, 10) == (1, 0)
    assert plan_prefetch(1.0, 1.0, 1000, 2000, 10) == (1, 0)
    assert plan_prefetch(1.0, 1.0, 1000, 1500, 10) == (0, 0)
    assert plan_prefetch(1.0, 1.0, 1000, 10**9, 3) == (1, 3)
    assert plan_prefetch(1.0, 0.0, 1000, 10**9, 5) == (4, 5)
    assert plan_prefetch(1.0, 1.0, 1000, 10000, 0) == (0, 0)


def test_offloader_cpu_fallback_is_noop():
    if CUDA:
        return
    model = _build(embed=64, layers=2, vocab=200)
    offloader = LayerwiseOffloader(model, device=None)
    offloader.attach()
    assert not offloader.active
    x = torch.randint(1, 200, (1, 8))
    logits, _, _ = model(x)
    assert logits.shape == (1, 8, 200)


def test_offloaded_forward_matches_gpu_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 2000, (1, 32), device=DEVICE)

    resident = _build(seed=9, device=DEVICE)
    with torch.no_grad():
        ref, _, _ = resident(x)

    offloaded = _build(seed=9, device="cpu")
    offloader = offload_model(offloaded, device=DEVICE, prefetch_depth=1)
    assert offloader.active

    with torch.no_grad():
        out, _, _ = offloaded(x)

    assert torch.allclose(out, ref, atol=1e-5)

    offloader.detach()
    assert all(
        p.data.device.type == "cuda" for p in offloaded.blocks.parameters()
    )


def test_offloaded_generation_matches_gpu_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    class Tok:
        eos_id = 1999
        pad_id = 0

    prompt = torch.randint(1, 2000, (1, 12), device=DEVICE)

    resident = _build(seed=9, device=DEVICE)
    ref_ids = generate(
        resident, Tok(), prompt, max_new_tokens=24, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    offloaded = _build(seed=9, device="cpu")
    offloader = offload_model(offloaded, device=DEVICE, prefetch_depth=2)

    ids = generate(
        offloaded, Tok(), prompt, max_new_tokens=24, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert ids == ref_ids
    offloader.detach()


def test_offloaded_speculative_matches_plain():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    class Tok:
        eos_id = 1999
        pad_id = 0

    prompt = torch.randint(1, 2000, (1, 12), device=DEVICE)

    target = _build(seed=9, device=DEVICE)
    plain_ids = generate(
        target, Tok(), prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    off_target = _build(seed=9, device="cpu")
    offloader = offload_model(off_target, device=DEVICE, prefetch_depth=2)

    draft = _build(seed=9, embed=64, layers=2, vocab=2000, device=DEVICE)

    spec_ids, stats = speculative_generate(
        off_target, draft, Tok(), prompt,
        max_new_tokens=20, num_draft_tokens=4, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert spec_ids == plain_ids
    offloader.detach()


def test_offloading_reduces_peak_vram():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 2000, (1, 32), device=DEVICE)

    resident = _build(seed=9, device=DEVICE)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        resident(x)
    peak_resident = torch.cuda.max_memory_allocated()
    del resident
    torch.cuda.empty_cache()

    offloaded = _build(seed=9, device="cpu")
    offloader = offload_model(offloaded, device=DEVICE, prefetch_depth=1)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        offloaded(x)
    peak_offloaded = torch.cuda.max_memory_allocated()

    assert peak_offloaded < peak_resident * 0.75
    offloader.detach()


def test_zero_prefetch_depth_stays_correct_across_passes():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    class Tok:
        eos_id = 1999
        pad_id = 0

    prompt = torch.randint(1, 2000, (1, 12), device=DEVICE)

    resident = _build(seed=9, device=DEVICE)
    ref_ids = generate(
        resident, Tok(), prompt, max_new_tokens=24, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    offloaded = _build(seed=9, device="cpu")
    offloader = offload_model(offloaded, device=DEVICE, prefetch_depth=0)

    ids = generate(
        offloaded, Tok(), prompt, max_new_tokens=24, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert ids == ref_ids
    offloader.detach()


def test_offloaded_int8_quantized_forward_matches_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 2000, (1, 32), device=DEVICE)

    resident = _build(seed=9, device=DEVICE)
    quantize_model(resident)
    with torch.no_grad():
        ref, _, _ = resident(x)
    del resident
    torch.cuda.empty_cache()

    offloaded = _build(seed=9, device="cpu")
    quantize_model(offloaded)
    offloader = offload_model(offloaded, device=DEVICE, prefetch_depth=1)

    for _ in range(2):
        with torch.no_grad():
            out, _, _ = offloaded(x)
        assert torch.allclose(out, ref, atol=1e-4)

    offloader.detach()


def test_auto_tune_profiles_and_plans():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    model = _build(seed=9, embed=128, layers=6, vocab=2000, device="cpu")
    warmup = torch.randint(1, 2000, (1, 8))

    offloader = offload_model(
        model, device=DEVICE, prefetch_depth=1,
        auto=True, warmup_ids=warmup,
        budget_bytes=4 * 128 * 128 * 4 * 6,
    )

    assert offloader.prefetch_depth >= 1
    assert offloader.resident >= 0

    x = warmup.to(DEVICE)
    with torch.no_grad():
        logits, _, _ = model(x)
    assert logits.shape == (1, 8, 2000)
    offloader.detach()


if __name__ == "__main__":
    test_plan_prefetch_math()
    test_offloader_cpu_fallback_is_noop()
    test_offloaded_forward_matches_gpu_resident()
    test_offloaded_generation_matches_gpu_resident()
    test_offloaded_speculative_matches_plain()
    test_zero_prefetch_depth_stays_correct_across_passes()
    test_offloaded_int8_quantized_forward_matches_resident()
    test_offloading_reduces_peak_vram()
    test_auto_tune_profiles_and_plans()
    print("all tests passed")
