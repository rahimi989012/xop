import json
import sys
import tempfile
import time
import shutil
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, "gptpkg")
sys.path.insert(0, ".")

from gptmodel import (
    CUDAGraphDecoder,
    LMCacheTieredStore,
    MiniCacheManager,
    QuestPageSelector,
    ShadowKVCacheManager,
    build_model,
    chunked_linear_cross_entropy,
    generate_lookahead,
    generate_magicdec,
    quantize_model_quarot,
)
from myagent.context import PromptCompressor
from myagent.retrieval import HippoRAGRetriever


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path("checkpoints/qwen2.5_coder_gold25k_best.pt")
    if not ckpt_path.exists():
        ckpt_path = Path("checkpoints/qwen2.5_coder_1.5b_transplanted.pt")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    sd = ckpt.pop("model_state_dict")
    ckpt["use_checkpointing"] = False

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(**ckpt, device=device)
    model.load_state_dict(sd)
    model.bfloat16().eval()

    bf16_vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    prompt = torch.randint(100, 10000, (1, 32), device=device)

    with torch.no_grad():
        logits, pk, pv = model(prompt)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        for _ in range(3):
            logits, pk, pv = model(nxt, past_keys=pk, past_values=pv)
            nxt = logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.no_grad():
        logits, pk, pv = model(prompt)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        for _ in range(31):
            logits, pk, pv = model(nxt, past_keys=pk, past_values=pv)
            nxt = logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    eager_dt = time.perf_counter() - t0
    eager_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    eager_tps = 32.0 / eager_dt

    t_prefill_0 = time.perf_counter()
    long_prompt = torch.randint(100, 10000, (1, 256), device=device)
    with torch.no_grad():
        _, long_pk, long_pv = model(long_prompt)
    torch.cuda.synchronize()
    prefill_miss_ms = (time.perf_counter() - t_prefill_0) * 1000.0

    tmp_disk = Path(tempfile.mkdtemp())
    try:
        lm = LMCacheTieredStore(chunk_size=64, max_ram_chunks=64, disk_dir=tmp_disk)
        toks_list = long_prompt[0].tolist()
        lm.put_sequence(toks_list, long_pk, long_pv)
        t_hit_0 = time.perf_counter()
        matched, hit_k, hit_v = lm.get_prefix(toks_list, device=device)
        torch.cuda.synchronize()
        lmcache_hit_ms = (time.perf_counter() - t_hit_0) * 1000.0
    finally:
        shutil.rmtree(tmp_disk)

    dec = CUDAGraphDecoder(model, batch_size=1, max_len=256)
    captured = dec.capture()
    _ = dec.generate(prompt, max_new_tokens=32)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t1 = time.perf_counter()
    _ = dec.generate(prompt, max_new_tokens=32)
    torch.cuda.synchronize()
    graph_dt = time.perf_counter() - t1
    graph_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    graph_tps = 32.0 / graph_dt

    t_look = time.perf_counter()
    _ = generate_lookahead(model, prompt, max_new_tokens=32, window_size=4, ngram_size=3)
    torch.cuda.synchronize()
    lookahead_tps = 32.0 / (time.perf_counter() - t_look)

    t_mag = time.perf_counter()
    _ = generate_magicdec(model, long_prompt, max_new_tokens=32, draft_steps=3, sink_tokens=4, draft_window=32)
    torch.cuda.synchronize()
    magicdec_tps = 32.0 / (time.perf_counter() - t_mag)

    q_k = torch.randn(28, 2, 1024, 128, dtype=torch.bfloat16)
    q_v = torch.randn(28, 2, 1024, 128, dtype=torch.bfloat16)
    raw_kv_1024_mb = (q_k.numel() * 2 + q_v.numel() * 2) / (1024 ** 2)
    mc = MiniCacheManager(outlier_ratio=0.05)
    merged_mb = 0.0
    for l in range(0, 28, 2):
        pkg = mc.merge_layer_pair(q_k[l:l+1], q_v[l:l+1], q_k[l+1:l+2], q_v[l+1:l+2])
        for branch in ("k", "v"):
            b = pkg[branch]
            merged_mb += (
                b["shared_dir"].numel() * 2
                + b["norm1"].numel() * 2
                + b["norm2"].numel() * 2
                + b["outlier_1"].numel() * 2
                + b["outlier_2"].numel() * 2
            ) / (1024 ** 2)

    del dec, pk, pv, long_pk, long_pv, hit_k, hit_v
    torch.cuda.empty_cache()

    model.cpu()
    torch.cuda.empty_cache()
    n_q = quantize_model_quarot(model, bits=4, target_names=("queries", "keys", "values", "fc_out", "w1", "w2", "w3"))
    quarot_total_mb = (
        sum(p.numel() * p.element_size() for p in model.parameters())
        + sum(b.numel() * b.element_size() for b in model.buffers())
    ) / (1024 ** 2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    h = torch.randn(2, 512, 1536, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(151936, 1536, device=device, dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, 151936, (2, 512), device=device)

    logits_full = nn.functional.linear(h, w)
    loss_full = nn.functional.cross_entropy(logits_full.reshape(-1, 151936), tgt.reshape(-1))
    loss_full.backward()
    ce_full_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del logits_full, loss_full
    h.grad = None
    w.grad = None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    loss_chunk = chunked_linear_cross_entropy(h, w, tgt, chunk_size=128)
    loss_chunk.backward()
    ce_chunk_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    pc = PromptCompressor(target_ratio=0.5)
    sample_prompt = (Path("myagent/agent.py").read_text(encoding="utf-8")[:6000])
    comp_prompt = pc.compress(sample_prompt)

    t_ppr0 = time.perf_counter()
    ret = HippoRAGRetriever("myagent")
    ppr_hits = ret.query("temporal memory graph ppr retrieval", top_k=3, use_ppr=True)
    ppr_ms = (time.perf_counter() - t_ppr0) * 1000.0

    out = {
        "qwen_1_5b_bf16_vram_mb": round(bf16_vram_mb, 2),
        "qwen_1_5b_quarot_4bit_footprint_mb": round(quarot_total_mb, 2),
        "qwen_quarot_layers_replaced": n_q,
        "qwen_weight_compression_x": round(bf16_vram_mb / quarot_total_mb, 2),
        "qwen_eager_32tok_tps": round(eager_tps, 2),
        "qwen_cuda_graph_32tok_tps": round(graph_tps, 2),
        "qwen_cuda_graph_captured": captured,
        "qwen_cuda_graph_speedup_x": round(graph_tps / eager_tps, 2),
        "qwen_lookahead_32tok_tps": round(lookahead_tps, 2),
        "qwen_magicdec_256ctx_32tok_tps": round(magicdec_tps, 2),
        "qwen_eager_peak_vram_mb": round(eager_peak_mb, 2),
        "qwen_cuda_graph_peak_vram_mb": round(graph_peak_mb, 2),
        "qwen_256tok_prefill_miss_ms": round(prefill_miss_ms, 2),
        "qwen_256tok_lmcache_hit_ms": round(lmcache_hit_ms, 2),
        "qwen_lmcache_ttft_speedup_x": round(prefill_miss_ms / max(lmcache_hit_ms, 0.01), 2),
        "qwen_minicache_raw_1024_mb": round(raw_kv_1024_mb, 2),
        "qwen_minicache_merged_1024_mb": round(merged_mb, 2),
        "qwen_minicache_reduction_x": round(raw_kv_1024_mb / merged_mb, 2),
        "ce_2x512_full_vram_mb": round(ce_full_mb, 2),
        "ce_2x512_chunked_vram_mb": round(ce_chunk_mb, 2),
        "ce_2x512_vram_saved_mb": round(ce_full_mb - ce_chunk_mb, 2),
        "prompt_compress_ratio": round(len(comp_prompt) / len(sample_prompt), 3),
        "hipporag_ppr_query_ms": round(ppr_ms, 2),
        "hipporag_top_hit": ppr_hits[0]["path"] if ppr_hits else None,
    }
    Path("scratch/bench_qwen_real_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
