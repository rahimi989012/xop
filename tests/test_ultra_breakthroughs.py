import math
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gptmodel.nsa import NativeSparseAttention, InfiniAttention
from gptmodel.layer_arch import (
    CrossLayerAttention,
    CrossLayerAttentionManager,
    YoCoDecoderStack,
)
from gptmodel.kv_compression import (
    PyramidKVCacheManager,
    KIVIQuantizedKVCache,
    SnapKVEvictor,
)
from gptmodel.mxfp4 import (
    quantize_to_mxfp4,
    dequantize_mxfp4,
    MXFP4Linear,
    HybridPrecisionPipeline,
)
from gptmodel.speculative_tree import (
    Eagle2DraftHead,
    DynamicTreeDraftEngine,
    generate_eagle2_speculative,
)
from gptmodel.flash_decode import (
    flash_decode_chunked,
    ChunkedPrefillScheduler,
    generate_chunked_prefill,
)
from gptmodel.model import build_model


def test_nsa():
    B, T, C, H = 2, 64, 64, 4
    nsa = NativeSparseAttention(embed_size=C, heads=H, block_size=16, top_k_blocks=2, window_size=16)
    x = torch.randn(B, T, C)
    out, present_kv = nsa(x)
    assert out.shape == (B, T, C)
    assert len(present_kv) == 2
    assert present_kv[0].shape == (B, H, T, C // H)

    loss = out.sum()
    loss.backward()
    assert nsa.q_proj.weight.grad is not None


def test_infini_attention():
    B, T, C, H = 2, 32, 64, 4
    infini = InfiniAttention(embed_size=C, heads=H)
    x1 = torch.randn(B, T, C)
    out1, mem1 = infini(x1)
    assert out1.shape == (B, T, C)
    assert mem1[0].shape == (B, H, C // H, C // H)
    assert mem1[1].shape == (B, H, C // H, 1)

    x2 = torch.randn(B, 16, C)
    out2, mem2 = infini(x2, memory=mem1)
    assert out2.shape == (B, 16, C)
    assert not torch.allclose(mem1[0], mem2[0])


def test_cross_layer_attention():
    manager = CrossLayerAttentionManager(num_layers=4, sharing_ratio=2)
    assert manager.is_anchor(0) and not manager.is_anchor(1)
    assert manager.is_anchor(2) and not manager.is_anchor(3)
    assert manager.num_active_kv_layers() == 2

    anchor = CrossLayerAttention(embed_size=64, heads=4, is_anchor=True)
    follower = CrossLayerAttention(embed_size=64, heads=4, is_anchor=False)

    x = torch.randn(2, 16, 64)
    out_a, shared_kv = anchor(x)
    assert out_a.shape == (2, 16, 64)

    out_f, _ = follower(x, shared_kv=shared_kv)
    assert out_f.shape == (2, 16, 64)


def test_yoco_decoder_stack():
    yoco = YoCoDecoderStack(num_layers=4, embed_size=64, heads=4)
    x = torch.randn(2, 32, 64)
    out, global_kv = yoco(x)
    assert out.shape == (2, 32, 64)
    assert len(global_kv) == 2
    assert global_kv[0].shape == (2, 4, 32, 16)


def test_pyramid_kv():
    manager = PyramidKVCacheManager(num_layers=4, base_budget=64, min_budget=16, window_size=8)
    assert manager.get_budget(0) > manager.get_budget(3)
    k = torch.randn(2, 4, 128, 16)
    v = torch.randn(2, 4, 128, 16)
    k_p, v_p = manager.prune_layer_kv(layer_idx=3, k=k, v=v)
    assert k_p.size(-2) <= manager.get_budget(3)
    assert v_p.size(-2) <= manager.get_budget(3)


def test_kivi_quantized_kv():
    k = torch.randn(2, 4, 64, 16)
    v = torch.randn(2, 4, 64, 16)
    cache = KIVIQuantizedKVCache(bits=2)
    cache.quantize_and_pack(k, v)
    assert cache.k_packed.dtype == torch.uint8
    assert cache.v_packed.dtype == torch.uint8

    k_deq, v_deq = cache.dequantize(target_dtype=torch.float32)
    assert k_deq.shape == k.shape
    assert v_deq.shape == v.shape
    assert cache.memory_bytes() < (k.numel() + v.numel()) * 2


def test_snap_kv():
    evictor = SnapKVEvictor(observation_window=16, target_compression_ratio=0.5, anchor_tokens=8)
    k = torch.randn(2, 4, 64, 16)
    v = torch.randn(2, 4, 64, 16)
    attn = torch.softmax(torch.randn(2, 4, 16, 64), dim=-1)
    k_c, v_c, indices = evictor.compress_kv(k, v, attn)
    assert k_c.size(-2) < 64
    assert v_c.size(-2) < 64
    assert indices[0].item() == 0


def test_mxfp4():
    w = torch.randn(64, 128)
    packed, scales, shape, pad = quantize_to_mxfp4(w, block_size=32)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (w.numel() + pad) // 2

    w_rec = dequantize_mxfp4(packed, scales, shape, pad, block_size=32, target_dtype=torch.float32)
    assert w_rec.shape == w.shape
    err = (w - w_rec).abs().mean().item()
    assert err < 0.6

    linear = nn.Linear(128, 64, bias=True)
    mxfp4_layer = MXFP4Linear.from_float(linear, block_size=32)
    x = torch.randn(2, 16, 128)
    out = mxfp4_layer(x)
    assert out.shape == (2, 16, 64)


def test_hybrid_precision():
    class DummyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 64)
            self.mlp_fc1 = nn.Linear(64, 128)
            self.mlp_fc2 = nn.Linear(128, 64)

        def forward(self, x):
            return self.mlp_fc2(F.silu(self.mlp_fc1(self.q_proj(x))))

    net = DummyNet()
    hp = HybridPrecisionPipeline(net)
    hp.apply_hybrid()

    from gptmodel.bitnet import BitLinear
    assert isinstance(net.mlp_fc1, BitLinear)
    assert isinstance(net.mlp_fc2, BitLinear)
    assert isinstance(net.q_proj, MXFP4Linear)

    x = torch.randn(2, 8, 64)
    out = net(x)
    assert out.shape == (2, 8, 64)


def test_eagle2_speculative():
    embed_size = 64
    vocab_size = 128
    draft_head = Eagle2DraftHead(embed_size, vocab_size)

    hidden = torch.randn(1, 1, vocab_size)
    tok_emb_fn = nn.Embedding(vocab_size, embed_size)
    engine = DynamicTreeDraftEngine(draft_head, tok_emb_fn, max_tree_size=6)

    tree_toks, tree_parents, tree_mask = engine.build_draft_tree(hidden, initial_token_id=5, depth=2)
    assert len(tree_toks) > 1
    assert tree_mask.shape == (len(tree_toks), len(tree_toks))

    target_logits = torch.randn(1, len(tree_toks), vocab_size)
    accepted = engine.verify_tree(target_logits, tree_toks, tree_parents)
    assert len(accepted) >= 1


def test_flash_decode_chunked():
    B, H, q_len, D = 2, 4, 1, 16
    total_T = 128
    q = torch.randn(B, H, q_len, D)
    k = torch.randn(B, H, total_T, D)
    v = torch.randn(B, H, total_T, D)

    scale = 1.0 / math.sqrt(D)
    ref_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    ref_attn = F.softmax(ref_scores, dim=-1)
    ref_out = torch.matmul(ref_attn, v)

    chunked_out = flash_decode_chunked(q, k, v, chunk_size=32)
    assert torch.allclose(ref_out, chunked_out, atol=1e-4)


def test_chunked_prefill():
    model = build_model(vocab_size=128, pad_id=0, embed_size=64, num_layers=2, heads=4)
    model.eval()

    scheduler = ChunkedPrefillScheduler(model, chunk_size=32)
    prompt = torch.randint(1, 128, (1, 80))
    out, kv = scheduler.prefill(prompt)
    assert out.shape == (1, 16, 128)
    assert len(kv) == 2

    gen = generate_chunked_prefill(model, prompt, max_new_tokens=5, chunk_size=32, temperature=0.0)
    assert gen.shape == (1, 85)


def test_gpt_nsa_and_infini_integration():
    model_nsa = build_model(vocab_size=128, pad_id=0, embed_size=64, num_layers=2, heads=4, attention_type="nsa")
    x = torch.randint(1, 128, (2, 32))
    out_nsa, _, _ = model_nsa(x)
    assert out_nsa.shape == (2, 32, 128)

    model_inf = build_model(vocab_size=128, pad_id=0, embed_size=64, num_layers=2, heads=4, attention_type="infini")
    out_inf, _, _ = model_inf(x)
    assert out_inf.shape == (2, 32, 128)


if __name__ == "__main__":
    test_nsa()
    test_infini_attention()
    test_cross_layer_attention()
    test_yoco_decoder_stack()
    test_pyramid_kv()
    test_kivi_quantized_kv()
    test_snap_kv()
    test_mxfp4()
    test_hybrid_precision()
    test_eagle2_speculative()
    test_flash_decode_chunked()
    test_chunked_prefill()
    test_gpt_nsa_and_infini_integration()
    print("all 12 ultra breakthrough tests passed")
