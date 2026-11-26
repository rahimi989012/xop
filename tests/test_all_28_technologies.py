import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gptmodel import (
    ChunkedPrefillScheduler,
    CUDAGraphDecoder,
    DMCAccumulator,
    DeepGEMMMoEAdapter,
    DeepSeekMoE,
    DeepSeekSparseAttention,
    Eagle3DraftHead,
    EngramMemoryLayer,
    ExpectedAttentionEvictor,
    FlexPrefillAttention,
    GatedDeltaNetBlock,
    LMCacheTieredStore,
    LigerFusedCrossEntropy,
    MInferencePrefill,
    MiniCacheManager,
    MixtureOfRecursionsBlock,
    MoEFeedForward,
    MultiHeadLatentAttention,
    PagedEvictionManager,
    QuaRotLinear,
    QuestPageSelector,
    RingAttentionContext,
    ShadowKVCacheManager,
    SpinQuantCalibrator,
    TitansNeuralMemory,
    TokenMergeLayer,
    attn_kernel_forward,
    build_model,
    chunked_linear_cross_entropy,
    compute_loss,
    fused_rms_norm,
    fused_swiglu,
    fwht,
    generate_eagle3_speculative,
    generate_jacobi,
    generate_lookahead,
    generate_magicdec,
    jacobi_forcing_loss,
    mla_absorbed_forward,
    quantize_model_quarot,
)


def test_1_eagle3():
    m = build_model(vocab_size=64, pad_id=0, embed_size=32, num_layers=3, heads=4, kv_heads=2, max_length=128)
    head = Eagle3DraftHead(embed_size=32, vocab_size=64, hidden_size=32, num_fused_layers=3)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = generate_eagle3_speculative(m, head, prompt, max_new_tokens=5, max_tree_size=4)
    assert out.shape[1] >= 4


def test_2_3_4_parallel_decoders():
    m = build_model(vocab_size=64, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=128)
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    out_j = generate_jacobi(m, prompt, max_new_tokens=6, block_len=3, max_jacobi_iters=2)
    assert out_j.shape[1] >= prompt.size(1) + 1
    loss_j = jacobi_forcing_loss(m, torch.randint(1, 64, (2, 10)), torch.randint(1, 64, (2, 10)), block_len=3)
    assert loss_j.item() > 0

    out_l = generate_lookahead(m, torch.tensor([[1, 2, 1, 2, 1]], dtype=torch.long), max_new_tokens=6, window_size=3, ngram_size=2)
    assert out_l.shape[1] >= 6

    long_prompt = torch.randint(1, 64, (1, 44))
    out_m = generate_magicdec(m, long_prompt, max_new_tokens=5, draft_steps=2, sink_tokens=4, draft_window=8)
    assert out_m.shape[1] >= 45


def test_5_6_7_kernels_and_mla_moe():
    q = torch.randn(1, 4, 32, 32)
    k = torch.randn(1, 4, 32, 32)
    v = torch.randn(1, 4, 32, 32)
    for b in ("sdpa", "sage", "sparge", "fa3", "fa4"):
        out = attn_kernel_forward(q, k, v, is_causal=True, backend=b, block_size=8)
        assert out.shape == q.shape
        assert not torch.isnan(out).any()

    mla = MultiHeadLatentAttention(embed_size=32, heads=4, qk_rope_head_dim=8, absorb_weights=True)
    x = torch.randn(1, 6, 32)
    out_mla, nk, nv = mla(x, is_causal=True)
    assert out_mla.shape == x.shape

    moe = MoEFeedForward(embed_size=32, hidden_dim=64, num_experts=4, top_k=2)
    dg = DeepGEMMMoEAdapter.from_moe(moe)
    out_dg = dg(x)
    assert out_dg.shape == x.shape


def test_8_fused_and_chunked_ce():
    h = torch.randn(2, 12, 32, requires_grad=True)
    w = nn.Parameter(torch.randn(100, 32))
    targets = torch.randint(0, 100, (2, 12))
    ref = nn.functional.cross_entropy(nn.functional.linear(h, w).reshape(-1, 100), targets.reshape(-1))
    ref.backward()
    ref_gh = h.grad.clone()
    ref_gw = w.grad.clone()
    h.grad = None
    w.grad = None

    chunked = chunked_linear_cross_entropy(h, w, targets, chunk_size=5)
    assert torch.allclose(ref, chunked, atol=1e-4)
    chunked.backward()
    assert torch.allclose(ref_gh, h.grad, atol=1e-4)
    assert torch.allclose(ref_gw, w.grad, atol=1e-4)

    loss_mod = LigerFusedCrossEntropy(chunk_size=6)
    l2 = loss_mod(h, w, targets)
    assert torch.allclose(ref, l2, atol=1e-4)

    rm = fused_rms_norm(h, torch.ones(32))
    assert rm.shape == h.shape
    sw = fused_swiglu(h, torch.randn(64, 32), torch.randn(64, 32), torch.randn(32, 64))
    assert sw.shape == h.shape

    m = build_model(vocab_size=64, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2)
    l_train = compute_loss(
        m, torch.randint(1, 64, (2, 8)), torch.randint(1, 64, (2, 8)),
        nn.CrossEntropyLoss(ignore_index=-100), "cpu", torch.float32, False, use_chunked_ce=True, chunk_size=4
    )
    assert l_train.item() > 0


def test_9_cuda_graph_static_kv():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(vocab_size=64, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=64, device=device)
    for b in m.blocks:
        b.self_attention.rope.prewarm(64, torch.device(device))
    dec = CUDAGraphDecoder(m, batch_size=1, max_len=64)
    if device == "cuda":
        assert dec.capture()
    out = dec.generate(torch.tensor([[1, 2, 3]], device=device), max_new_tokens=5)
    assert out.shape == (1, 8)


def test_10_11_12_22_23_20_architectures():
    m = build_model(
        vocab_size=128, pad_id=0, embed_size=32, num_layers=4, heads=4, kv_heads=4,
        layer_types=["deltanet", "dsa", "titans", "attention"],
        use_engram=True, engram_table_size=256, mor_recursions=2, token_merge_ratio=0.25, max_length=64,
    )
    x = torch.randint(1, 128, (1, 12))
    logits, ks, vs = m(x)
    assert logits.shape[0] == 1 and logits.shape[-1] == 128
    assert logits.shape[1] <= 12

    dn = GatedDeltaNetBlock(32, heads=4)
    out_dn, s1, _ = dn(torch.randn(1, 5, 32))
    out_dn2, s2, _ = dn(torch.randn(1, 1, 32), past_key=s1)
    assert s1.shape == s2.shape

    tm = TitansNeuralMemory(32)
    with torch.no_grad():
        o1, w1, w2 = tm(torch.randn(1, 4, 32))
        o2, w1b, w2b = tm(torch.randn(1, 2, 32), past_key=w1, past_value=w2)
    assert o2.shape == (1, 2, 32)
    assert not torch.allclose(w1, w1b)

    eng = EngramMemoryLayer(32, table_size=128, offloaded=True)
    pf = eng.prefetch_ids(torch.randint(1, 100, (1, 6)))
    eo = eng(torch.randn(1, 6, 32), prefetched=pf)
    assert eo.shape == (1, 6, 32)


def test_13_14_15_16_17_19_21_kv_systems():
    k = torch.randn(1, 2, 64, 32)
    v = torch.randn(1, 2, 64, 32)
    q = torch.randn(1, 2, 1, 32)

    sh = ShadowKVCacheManager(rank=8, chunk_size=8, top_k_chunks=2)
    sh.compress_and_offload(0, k, v)
    k_rec, v_rec = sh.reconstruct_sparse_kv(0, q, recent_window=8)
    assert k_rec.size(2) < 64 and v_rec.size(2) == k_rec.size(2)

    qs = QuestPageSelector(page_size=8, token_budget=24)
    kq, vq = qs.select_kv(q, k, v)
    assert kq.size(2) == 24

    mi = MInferencePrefill(vertical_size=4, slash_size=8)
    mask_a = mi.build_sparse_mask(torch.randn(1, 2, 24, 32), torch.randn(1, 2, 24, 32), pattern="a_shape")
    assert mask_a.shape == (1, 2, 24, 24)
    flex = FlexPrefillAttention(cdf_threshold=0.9, min_budget=8, block_size=8)
    out_fl = flex(torch.randn(1, 2, 24, 32), torch.randn(1, 2, 24, 32), torch.randn(1, 2, 24, 32))
    assert out_fl.shape == (1, 2, 24, 32)

    mc = MiniCacheManager(outlier_ratio=0.05)
    merged = mc.merge_layer_pair(k, v, k * 0.9, v * 0.9)
    (rk1, rv1), (rk2, rv2) = mc.restore_layer_pair(merged)
    assert rk1.shape == k.shape and rv2.shape == v.shape

    ea = ExpectedAttentionEvictor(sink_tokens=4, window_size=8, budget=20)
    ke, ve = ea.evict(torch.randn(1, 2, 4, 32), k, v)
    assert ke.size(2) == 20

    pe = PagedEvictionManager(page_size=8, max_pages=3)
    kp, vp = pe.evict_pages(k, v, torch.randn(1, 2, 4, 32))
    assert kp.size(2) == 24

    dmc = DMCAccumulator(32, 2)
    dmc.eval()
    kd, vd, _ = dmc(torch.randn(1, 2, 32), k[:, :, :8, :], v[:, :, :8, :], torch.randn(1, 2, 2, 32), torch.randn(1, 2, 2, 32))
    assert kd.size(2) <= 10

    tmp = Path(tempfile.mkdtemp())
    try:
        lm = LMCacheTieredStore(chunk_size=4, max_ram_chunks=1, disk_dir=tmp)
        lm.put_sequence([10, 11, 12, 13, 14, 15, 16, 17], [k[:, :, :8, :]], [v[:, :, :8, :]])
        hit_toks, hks, hvs = lm.get_prefix([10, 11, 12, 13, 14, 15, 16, 17])
        assert hit_toks == 8 and hks[0].size(2) == 8
    finally:
        shutil.rmtree(tmp)

    ring = RingAttentionContext(num_shards=4)
    ro = ring.forward_sharded(torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16), torch.randn(1, 2, 16, 16))
    assert ro.shape == (1, 2, 16, 16)


def test_18_quarot_spinquant():
    x = torch.randn(2, 6, 32)
    h1 = fwht(fwht(x))
    assert torch.allclose(x, h1, atol=1e-4)

    lin = nn.Linear(32, 32, bias=False)
    ql = QuaRotLinear.from_float(lin, bits=4)
    out = ql(x)
    assert out.shape == x.shape

    cal = SpinQuantCalibrator(32)
    rot = cal.optimize_rotation(x.reshape(-1, 32), steps=5)
    assert rot.shape == (32, 32)

    m = build_model(vocab_size=64, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2)
    n_rep = quantize_model_quarot(m, bits=4)
    assert n_rep > 0
    logits, _, _ = m(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, 64)


if __name__ == "__main__":
    test_1_eagle3()
    test_2_3_4_parallel_decoders()
    test_5_6_7_kernels_and_mla_moe()
    test_8_fused_and_chunked_ce()
    test_9_cuda_graph_static_kv()
    test_10_11_12_22_23_20_architectures()
    test_13_14_15_16_17_19_21_kv_systems()
    test_18_quarot_spinquant()
    print("all 2026 model/kernel/kv/quant tests passed")
