import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.expert_offload import moe_param_ids, offload_experts
from gptmodel.generation import generate
from gptmodel.model import build_model
from gptmodel.offload import offload_model
from gptmodel.quantize import quantize_model

CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda") if CUDA else torch.device("cpu")


def _build(seed=21, embed=128, layers=4, experts=8, top_k=2, device="cpu"):
    torch.manual_seed(seed)
    return build_model(
        vocab_size=1000, pad_id=0, embed_size=embed, num_layers=layers,
        heads=4, kv_heads=2, max_length=128,
        use_checkpointing=False, dropout=0.0,
        use_moe=True, num_experts=experts, moe_top_k=top_k,
        device=device,
    ).eval()


class _Tok:
    eos_id = 999
    pad_id = 0


def test_moe_param_ids_covers_gate_and_experts():
    model = _build(embed=64, layers=2, experts=4)

    ids = moe_param_ids(model)

    n_moe_params = 0
    seen = set()
    for module in model.modules():
        from gptmodel.moe import MoEFeedForward

        if isinstance(module, MoEFeedForward):
            for p in module.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    n_moe_params += 1

    assert len(ids) == n_moe_params
    assert all(isinstance(i, int) for i in ids)


def test_cpu_fallback_is_noop():
    if CUDA:
        return
    model = _build(embed=64, layers=2, experts=4)
    offloader = offload_experts(model, device=None)
    assert not offloader.active
    x = torch.randint(1, 1000, (1, 8))
    logits, _, _ = model(x)
    assert logits.shape == (1, 8, 1000)


def test_expert_offloaded_forward_matches_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 1000, (2, 32), device=DEVICE)

    resident = _build(seed=21, device=DEVICE)
    with torch.no_grad():
        ref, _, _ = resident(x)

    offloaded = _build(seed=21, device="cpu")
    offloader = offload_experts(offloaded, device=DEVICE, resident_experts=2)
    assert offloader.active

    for _ in range(3):
        with torch.no_grad():
            out, _, _ = offloaded(x)
        assert torch.allclose(out, ref, atol=1e-5)

    offloader.detach()
    assert all(
        p.data.device.type == "cpu"
        for module in offloaded.modules()
        if hasattr(module, "experts")
        for e in module.experts
        for p in e.parameters()
    )


def test_expert_offloaded_generation_matches_resident():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    prompt = torch.randint(1, 1000, (1, 10), device=DEVICE)

    resident = _build(seed=21, device=DEVICE)
    ref = generate(
        resident, _Tok(), prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    offloaded = _build(seed=21, device="cpu")
    offloader = offload_experts(offloaded, device=DEVICE, resident_experts=2)

    ids = generate(
        offloaded, _Tok(), prompt, max_new_tokens=20, temperature=0.0,
        top_k=None, top_p=None, min_p=None, repetition_penalty=1.0,
    )

    assert ids == ref
    offloader.detach()


def test_repeated_input_hits_resident_experts():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    model = _build(seed=21, device="cpu")
    offloader = offload_experts(model, device=DEVICE, resident_experts=4)

    x = torch.randint(1, 1000, (1, 16), device=DEVICE)

    with torch.no_grad():
        model(x)
    first_fetches = offloader.stats["expert_fetches"]

    with torch.no_grad():
        for _ in range(3):
            model(x)

    assert offloader.stats["expert_fetches"] == first_fetches
    assert offloader.hit_rate() > 0.5
    offloader.detach()


def test_tight_capacity_stays_correct():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    xs = [torch.randint(1, 1000, (1, 16), device=DEVICE) for _ in range(6)]

    resident = _build(seed=21, device=DEVICE)
    refs = []
    with torch.no_grad():
        for x in xs:
            out, _, _ = resident(x)
            refs.append(out.clone())

    offloaded = _build(seed=21, device="cpu")
    offloader = offload_experts(offloaded, device=DEVICE, resident_experts=1)

    with torch.no_grad():
        for i, x in enumerate(xs):
            out, _, _ = offloaded(x)
            assert torch.allclose(out, refs[i], atol=1e-5)

    assert offloader.stats["expert_evictions"] > 0
    offloader.detach()


def test_compose_with_layerwise_offload():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 1000, (1, 24), device=DEVICE)

    resident = _build(seed=21, device=DEVICE)
    with torch.no_grad():
        ref, _, _ = resident(x)

    offloaded = _build(seed=21, device="cpu")

    expert_offloader = offload_experts(offloaded, device=DEVICE, resident_experts=2)
    layer_offloader = offload_model(
        offloaded,
        device=DEVICE,
        prefetch_depth=1,
        exclude_param_ids=moe_param_ids(offloaded),
    )
    assert layer_offloader.active

    for _ in range(2):
        with torch.no_grad():
            out, _, _ = offloaded(x)
        assert torch.allclose(out, ref, atol=1e-5)

    layer_offloader.detach()
    expert_offloader.detach()


def test_compose_with_int8_quantization():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    x = torch.randint(1, 1000, (1, 24), device=DEVICE)

    resident = _build(seed=21, device=DEVICE)
    quantize_model(resident)
    with torch.no_grad():
        ref, _, _ = resident(x)

    offloaded = _build(seed=21, device="cpu")
    quantize_model(offloaded)
    offloader = offload_experts(offloaded, device=DEVICE, resident_experts=2)

    with torch.no_grad():
        out, _, _ = offloaded(x)

    assert torch.allclose(out, ref, atol=1e-4)
    offloader.detach()


if __name__ == "__main__":
    test_moe_param_ids_covers_gate_and_experts()
    test_cpu_fallback_is_noop()
    test_expert_offloaded_forward_matches_resident()
    test_expert_offloaded_generation_matches_resident()
    test_repeated_input_hits_resident_experts()
    test_tight_capacity_stays_correct()
    test_compose_with_layerwise_offload()
    test_compose_with_int8_quantization()
    print("all tests passed")
