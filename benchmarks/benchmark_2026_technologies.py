import ast
import io
import json
import sys
import time
import tokenize
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, ".")

from gptmodel import (
    CUDAGraphDecoder,
    ExpectedAttentionEvictor,
    FlexPrefillAttention,
    GatedDeltaNetBlock,
    MiniCacheManager,
    QuestPageSelector,
    ShadowKVCacheManager,
    attn_kernel_forward,
    build_model,
    chunked_linear_cross_entropy,
    quantize_model_quarot,
)


def audit_style(files):
    failures = []
    for fpath in files:
        p = Path(fpath)
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
        comments = [t for t in tokens if t.type == tokenize.COMMENT]
        tree = ast.parse(src)
        docstrings = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                    docstrings.append(node.lineno if hasattr(node, "lineno") else 1)
        if comments or docstrings:
            failures.append((fpath, len(comments), len(docstrings)))
    return failures


def run_benchmarks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"device": str(device)}

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        h = torch.randn(2, 256, 1536, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(151936, 1536, device=device, dtype=torch.bfloat16, requires_grad=True)
        tgt = torch.randint(0, 151936, (2, 256), device=device)

        logits_full = nn.functional.linear(h, w)
        loss_full = nn.functional.cross_entropy(logits_full.reshape(-1, 151936), tgt.reshape(-1))
        loss_full.backward()
        full_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        del logits_full, loss_full
        h.grad = None
        w.grad = None

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        loss_chunk = chunked_linear_cross_entropy(h, w, tgt, chunk_size=64)
        loss_chunk.backward()
        chunk_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        results["chunked_ce_peak_mb"] = round(chunk_peak_mb, 2)
        results["full_ce_peak_mb"] = round(full_peak_mb, 2)
        results["ce_vram_saved_mb"] = round(full_peak_mb - chunk_peak_mb, 2)
        del h, w, tgt, loss_chunk
        torch.cuda.empty_cache()

    m_fp = build_model(vocab_size=2048, pad_id=0, embed_size=256, num_layers=4, heads=8, kv_heads=2, max_length=512, device=device)
    fp_bytes = sum(p.numel() * p.element_size() for p in m_fp.parameters())
    quantize_model_quarot(m_fp, bits=4)
    q_bytes = sum(p.numel() * p.element_size() for p in m_fp.parameters()) + sum(b.numel() * b.element_size() for b in m_fp.buffers())
    results["quarot_4bit_compression_x"] = round(fp_bytes / max(q_bytes, 1), 2)

    m_graph = build_model(vocab_size=512, pad_id=0, embed_size=128, num_layers=4, heads=4, kv_heads=2, max_length=256, device=device).eval()
    for blk in m_graph.blocks:
        blk.self_attention.rope.prewarm(256, device)
    prompt = torch.randint(1, 512, (1, 16), device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        cur = prompt
        logits, pk, pv = m_graph(cur)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        for _ in range(31):
            logits, pk, pv = m_graph(nxt, past_keys=pk, past_values=pv)
            nxt = logits[:, -1:, :].argmax(dim=-1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    eager_dt = time.perf_counter() - t0

    dec = CUDAGraphDecoder(m_graph, batch_size=1, max_len=256)
    captured = dec.capture()
    _ = dec.generate(prompt, max_new_tokens=32)
    t1 = time.perf_counter()
    _ = dec.generate(prompt, max_new_tokens=32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    graph_dt = time.perf_counter() - t1
    results["eager_32tok_tps"] = round(32.0 / max(eager_dt, 1e-6), 1)
    results["cuda_graph_32tok_tps"] = round(32.0 / max(graph_dt, 1e-6), 1)
    results["cuda_graph_captured"] = bool(captured)

    k = torch.randn(1, 2, 1024, 64, device=device)
    v = torch.randn(1, 2, 1024, 64, device=device)
    q = torch.randn(1, 2, 1, 64, device=device)
    base_kv_kb = (k.numel() * k.element_size() + v.numel() * v.element_size()) / 1024.0

    sh = ShadowKVCacheManager(rank=16, chunk_size=16, top_k_chunks=4)
    sh.compress_and_offload(0, k, v)
    sh_gpu_kb = (sh.layers[0]["k_u"].numel() * 4 + sh.layers[0]["k_vh"].numel() * 4) / 1024.0
    kr, vr = sh.reconstruct_sparse_kv(0, q, recent_window=32)
    results["shadowkv_gpu_reduction_x"] = round(base_kv_kb / max(sh_gpu_kb, 1e-6), 2)

    qs = QuestPageSelector(page_size=16, token_budget=128)
    kq, vq = qs.select_kv(q, k, v)
    results["quest_active_kv_ratio"] = round(kq.size(2) / 1024.0, 3)

    ea = ExpectedAttentionEvictor(sink_tokens=4, window_size=32, budget=128)
    ke, _ = ea.evict(torch.randn(1, 2, 8, 64, device=device), k, v)
    results["expected_attn_kv_reduction_x"] = round(1024.0 / ke.size(2), 2)

    dn = GatedDeltaNetBlock(128, heads=4).to(device)
    _, s_512, _ = dn(torch.randn(1, 32, 128, device=device))
    results["deltanet_state_bytes"] = s_512.numel() * s_512.element_size()

    return results


if __name__ == "__main__":
    touched = [
        "src/gptmodel/core/architectures.py",
        "src/gptmodel/inference/kv_ultra.py",
        "src/gptmodel/inference/quant_rotation.py",
        "src/gptmodel/inference/kernels.py",
        "src/gptmodel/inference/decoders.py",
        "src/gptmodel/inference/speculative_tree.py",
        "src/gptmodel/core/model.py",
        "src/gptmodel/training/trainer.py",
        "src/gptmodel/inference/generation.py",
        "src/gptmodel/__init__.py",
        "src/gptmodel/tokenization/tokenizer.py",
        "src/gptmodel/tokenization/control_tokens.py",
        "src/gptmodel/serving/engine.py",
        "src/gptmodel/serving/protocols.py",
        "src/gptmodel/serving/server.py",
        "tests/test_all_28_technologies.py",
        "tests/test_tokenizer_control.py",
        "benchmarks/benchmark_2026_technologies.py",
    ]
    style_fails = audit_style(touched)
    assert not style_fails, f"Style audit failed: {style_fails}"
    bench = run_benchmarks()
    Path("benchmark_2026_results.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("STYLE AUDIT PASS: 0 comments, 0 docstrings")
    print(json.dumps(bench, indent=2))
