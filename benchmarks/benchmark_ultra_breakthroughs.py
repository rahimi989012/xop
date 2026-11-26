import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gptmodel.nsa import NativeSparseAttention, InfiniAttention
from gptmodel.layer_arch import CrossLayerAttentionManager, CrossLayerAttention, YoCoDecoderStack
from gptmodel.kv_compression import PyramidKVCacheManager, KIVIQuantizedKVCache, SnapKVEvictor
from gptmodel.mxfp4 import quantize_to_mxfp4, dequantize_mxfp4, MXFP4Linear, HybridPrecisionPipeline
from gptmodel.speculative_tree import Eagle2DraftHead, generate_eagle2_speculative
from gptmodel.flash_decode import flash_decode_chunked, ChunkedPrefillScheduler, generate_chunked_prefill
from gptmodel.model import build_model


def run_benchmarks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running benchmarks on: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    results = {}

    B, H, D = 1, 6, 64
    seq_lengths = [1024, 4096, 8192, 16384]
    kv_scaling = {}

    for seq in seq_lengths:
        k = torch.randn(B, H, seq, D, dtype=torch.float16, device=device)
        v = torch.randn(B, H, seq, D, dtype=torch.float16, device=device)
        raw_bytes = k.numel() * k.element_size() + v.numel() * v.element_size()

        kivi = KIVIQuantizedKVCache(bits=2)
        kivi.quantize_and_pack(k, v)
        kivi_bytes = kivi.memory_bytes()

        pyramid_mgr = PyramidKVCacheManager(num_layers=8, base_budget=min(seq, 2048), min_budget=128)
        k_pyr, v_pyr = pyramid_mgr.prune_layer_kv(layer_idx=6, k=k, v=v)
        pyramid_bytes = k_pyr.numel() * k_pyr.element_size() + v_pyr.numel() * v_pyr.element_size()

        kivi_pyr = KIVIQuantizedKVCache(bits=2)
        kivi_pyr.quantize_and_pack(k_pyr, v_pyr)
        compound_bytes = kivi_pyr.memory_bytes()

        kv_scaling[str(seq)] = {
            "uncompressed_kb": raw_bytes / 1024,
            "pyramid_kv_kb": pyramid_bytes / 1024,
            "kivi_2bit_kb": kivi_bytes / 1024,
            "compound_kb": compound_bytes / 1024,
            "compound_savings_ratio": raw_bytes / max(compound_bytes, 1),
        }

    results["kv_memory_scaling"] = kv_scaling

    embed_size = 384
    heads = 6
    from gptmodel.model import MultiHeadSelfAttention
    dense_attn = MultiHeadSelfAttention(embed_size, heads).to(device)
    nsa = NativeSparseAttention(embed_size, heads, block_size=32, top_k_blocks=4, window_size=64).to(device)
    x = torch.randn(1, 2048, embed_size, device=device)

    with torch.no_grad():
        for _ in range(3):
            _ = dense_attn(x)
            _ = nsa(x)

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        _ = dense_attn(x)
    torch.cuda.synchronize()
    dense_time = (time.time() - t0) / 10 * 1000

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        _ = nsa(x)
    torch.cuda.synchronize()
    nsa_time = (time.time() - t0) / 10 * 1000

    results["attention_latency_2048_ms"] = {
        "dense_attention_ms": dense_time,
        "native_sparse_attention_ms": nsa_time,
        "speedup": dense_time / max(nsa_time, 0.001),
    }

    q = torch.randn(1, H, 1, D, device=device)
    k_long = torch.randn(1, H, 4096, D, device=device)
    v_long = torch.randn(1, H, 4096, D, device=device)

    with torch.no_grad():
        for _ in range(5):
            _ = flash_decode_chunked(q, k_long, v_long, chunk_size=64)

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _ = flash_decode_chunked(q, k_long, v_long, chunk_size=64)
    torch.cuda.synchronize()
    flash_decode_latency = (time.time() - t0) / 50 * 1000

    results["flash_decoding_4096_step_ms"] = flash_decode_latency

    linear = nn.Linear(384, 1536, bias=False).to(device)
    fp32_bytes = linear.weight.numel() * 4
    fp16_bytes = linear.weight.numel() * 2

    mxfp4 = MXFP4Linear.from_float(linear, block_size=32).to(device)
    mxfp4_bytes = mxfp4.memory_bytes()

    from gptmodel.bitnet import BitLinear
    bitlinear = BitLinear.from_float(linear).to(device)
    bitnet_bytes = linear.weight.numel() * 1.58 / 8

    results["parameter_compression"] = {
        "fp32_bytes": fp32_bytes,
        "fp16_bytes": fp16_bytes,
        "mxfp4_bytes": mxfp4_bytes,
        "bitnet_1_58_bytes": bitnet_bytes,
        "mxfp4_savings": fp16_bytes / max(mxfp4_bytes, 1),
        "bitnet_savings": fp16_bytes / max(bitnet_bytes, 1),
    }

    model = build_model(vocab_size=512, pad_id=0, embed_size=128, num_layers=2, heads=4).to(device)
    model.eval()
    draft_head = Eagle2DraftHead(embed_size=128, vocab_size=512).to(device)
    draft_head.eval()

    prompt = torch.randint(1, 512, (1, 16), device=device)

    with torch.no_grad():
        t0 = time.time()
        for _ in range(5):
            curr = prompt.clone()
            for _ in range(20):
                out, _, _ = model(curr)
                nxt = out[:, -1, :].argmax(dim=-1, keepdim=True)
                curr = torch.cat([curr, nxt], dim=1)
        torch.cuda.synchronize()
        std_time = (time.time() - t0) / 5
        std_tok_s = 20 / std_time

        t0 = time.time()
        for _ in range(5):
            curr_spec = generate_eagle2_speculative(
                model=model,
                draft_head=draft_head,
                prompt_ids=prompt,
                max_new_tokens=20,
                max_tree_size=6,
                temperature=0.0,
            )
        torch.cuda.synchronize()
        eagle_time = (time.time() - t0) / 5
        eagle_tok_s = (curr_spec.size(1) - 16) / eagle_time

    results["speculative_eagle2"] = {
        "standard_tok_s": std_tok_s,
        "eagle2_speculative_tok_s": eagle_tok_s,
        "speedup": eagle_tok_s / max(std_tok_s, 0.001),
    }

    out_file = Path("benchmark_ultra_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Ultra breakthrough benchmark complete! Saved to benchmark_ultra_results.json")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run_benchmarks()
