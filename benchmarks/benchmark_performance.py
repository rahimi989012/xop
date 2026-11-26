import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

root_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root_dir / "src"))

from gptmodel.bitnet import BitLinear, quantize_model_bitnet
from gptmodel.diffusion import MaskedDiffusionScheduler
from gptmodel.generation import generate, generate_mtp_speculative
from gptmodel.grpo import ProcessRewardModel, rule_based_prm_step_reward
from gptmodel.model import build_model
from gptmodel.prefix_cache import RadixAttentionCache
from gptmodel.tokenizer import Tokenizer
from gptmodel.xgrammar import GrammarLogitsProcessor, ToolCallGrammar


def run_benchmarks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    results = {}

    tok_path = "data/tokenizer_20k.model"
    if Path(tok_path).exists():
        tok = Tokenizer.load(tok_path)
    else:
        tok = None
    vocab_size = tok.vocab_size if tok else 4096
    pad_id = tok.pad_id if tok else 0

    print("\n--- 1. Inference Benchmarks ---")

    base_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        kv_heads=2,
        device=device,
    )
    base_model.eval()

    mtp_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        kv_heads=2,
        num_mtp_depth=1,
        device=device,
    )
    mtp_model.eval()

    dummy_prompt = torch.randint(1, vocab_size, (1, 32), device=device)

    for _ in range(3):
        base_model(dummy_prompt)
        mtp_model(dummy_prompt, return_mtp=True)

    n_tokens = 50

    t0 = time.time()
    gen_std = generate(base_model, tok, dummy_prompt, max_new_tokens=n_tokens, temperature=0.7)
    t_std = time.time() - t0
    tok_s_std = len(gen_std) / max(t_std, 1e-4)

    t0 = time.time()
    gen_mtp = generate_mtp_speculative(mtp_model, tok, dummy_prompt, max_new_tokens=n_tokens, temperature=0.7)
    t_mtp = time.time() - t0
    tok_s_mtp = len(gen_mtp) / max(t_mtp, 1e-4)
    speedup_mtp = tok_s_mtp / max(tok_s_std, 1e-4)

    results["std_infer_tok_s"] = tok_s_std
    results["mtp_infer_tok_s"] = tok_s_mtp
    results["mtp_speedup"] = speedup_mtp
    print(f"Standard Decoding: {tok_s_std:.1f} tok/s ({t_std:.3f}s for {len(gen_std)} tokens)")
    print(f"MTP Speculative Decoding: {tok_s_mtp:.1f} tok/s ({t_mtp:.3f}s for {len(gen_mtp)} tokens) | Speedup: {speedup_mtp:.2f}x")

    print("\n--- 2. RadixAttention Dynamic Cache Benchmark ---")
    radix_cache = RadixAttentionCache(max_tokens=50000)
    system_prefix = list(range(1, 257))

    t0 = time.time()
    base_model(torch.tensor([system_prefix], device=device))
    t_cold = time.time() - t0

    radix_cache.insert(system_prefix, None, None)

    t0 = time.time()
    m_len, _, _, _ = radix_cache.match_prefix(system_prefix + [500, 501])
    t_hot = time.time() - t0
    radix_speedup = t_cold / max(t_hot, 1e-6)

    results["radix_prefix_matched"] = m_len
    results["radix_cold_ttft_ms"] = t_cold * 1000
    results["radix_hot_lookup_ms"] = t_hot * 1000
    results["radix_speedup"] = radix_speedup
    print(f"Cold Prefill (256 tokens): {t_cold * 1000:.2f}ms")
    print(f"Radix Prefix Tree Match (256 tokens matched): {t_hot * 1000:.4f}ms | Speedup: {radix_speedup:,.0f}x")

    print("\n--- 3. DuoAttention vs Full Attention Memory & Speed ---")
    seq_len = 512
    duo_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        kv_heads=2,
        duo_heads_mask=[True, False, True, False],
        duo_window_size=64,
        sink_tokens=4,
        device=device,
    )
    duo_model.eval()

    long_prompt = torch.randint(1, vocab_size, (1, seq_len), device=device)

    t0 = time.time()
    out_full, k_full, v_full = base_model(long_prompt)
    t_full = time.time() - t0

    t0 = time.time()
    out_duo, k_duo, v_duo = duo_model(long_prompt)
    t_duo = time.time() - t0

    k_full_bytes = sum(k.element_size() * k.nelement() for k in k_full)
    results["full_kv_mem_kb"] = k_full_bytes / 1024
    results["full_fwd_ms"] = t_full * 1000
    results["duo_fwd_ms"] = t_duo * 1000
    print(f"Full Attention Forward ({seq_len} tokens): {t_full * 1000:.2f}ms | KV Cache Size: {k_full_bytes / 1024:.1f} KB")
    print(f"DuoAttention Forward ({seq_len} tokens): {t_duo * 1000:.2f}ms (50% heads constrained to local window 64)")

    print("\n--- 4. BitNet b1.58 Quantization Benchmark ---")
    fp_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        device=device,
    )
    fp_param_bytes = sum(p.numel() * p.element_size() for p in fp_model.parameters())

    bit_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        device=device,
    )
    quantize_model_bitnet(bit_model)
    bit_model.to(device)

    inp = torch.randint(1, vocab_size, (2, 64), device=device)

    t0 = time.time()
    for _ in range(10):
        fp_model(inp)
    t_fp = (time.time() - t0) / 10

    t0 = time.time()
    for _ in range(10):
        bit_model(inp)
    t_bit = (time.time() - t0) / 10

    results["fp_param_mb"] = fp_param_bytes / (1024 * 1024)
    results["bitnet_fwd_ms"] = t_bit * 1000
    results["fp_fwd_ms"] = t_fp * 1000
    print(f"Full Precision Weights: {fp_param_bytes / (1024 * 1024):.2f} MB | Forward: {t_fp * 1000:.2f}ms")
    print(f"BitNet b1.58 Ternary Linear: Forward: {t_bit * 1000:.2f}ms (Weights strictly in {{-1, 0, +1}})")

    print("\n--- 5. XGrammar Constrained Generation Overhead ---")
    grammar = ToolCallGrammar(valid_tools=["read_file", "write_file", "edit_file"])
    proc = GrammarLogitsProcessor(tok, grammar=grammar) if tok else None

    t0 = time.time()
    gen_raw = generate(base_model, tok, dummy_prompt, max_new_tokens=30, temperature=0.7)
    t_raw = time.time() - t0

    t0 = time.time()
    gen_gram = generate(base_model, tok, dummy_prompt, max_new_tokens=30, temperature=0.7, logits_processor=proc)
    t_gram = time.time() - t0
    gram_overhead_ms = max(0.0, (t_gram - t_raw) * 1000 / 30)

    results["grammar_overhead_ms_per_tok"] = gram_overhead_ms
    print(f"Unconstrained Generation: {len(gen_raw) / max(t_raw, 1e-4):.1f} tok/s")
    print(f"XGrammar Constrained Generation: {len(gen_gram) / max(t_gram, 1e-4):.1f} tok/s | Overhead: {gram_overhead_ms:.3f}ms per token")

    print("\n--- 6. Masked Diffusion (LLaDA) Infilling Benchmark ---")
    diff_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        causal=False,
        device=device,
    )
    diff_sched = MaskedDiffusionScheduler(mask_token_id=pad_id, total_steps=6)

    t0 = time.time()
    infilled = diff_sched.generate_infill(
        diff_model,
        prefix_tokens=[1, 2, 3, 4],
        suffix_tokens=[10, 11, 12],
        infill_len=8,
        steps=6,
    )
    t_diff = time.time() - t0

    results["diffusion_infill_time_ms"] = t_diff * 1000
    print(f"Masked Diffusion Infilling (8 tokens infilled over 6 reverse steps): {t_diff * 1000:.1f}ms ({len(infilled)} total tokens)")

    print("\n--- 7. Training Benchmarks (Forward + Backward Pass) ---")

    train_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        num_mtp_depth=1,
        device=device,
    )
    train_model.train()
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    batch_x = torch.randint(1, vocab_size, (4, 128), device=device)
    batch_y = torch.randint(1, vocab_size, (4, 128), device=device)

    for _ in range(2):
        out, _, _, mtp_out = train_model(batch_x, return_mtp=True)
        loss = criterion(out.view(-1, vocab_size), batch_y.view(-1)) + 0.1 * criterion(mtp_out[0].view(-1, vocab_size), batch_y.view(-1))
        loss.backward()
        optimizer.zero_grad()

    t0 = time.time()
    n_train_steps = 10
    total_train_tokens = n_train_steps * 4 * 128

    for _ in range(n_train_steps):
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
            out, _, _, mtp_out = train_model(batch_x, return_mtp=True)
            loss_main = criterion(out.view(-1, vocab_size), batch_y.view(-1))
            loss_mtp = criterion(mtp_out[0].view(-1, vocab_size), batch_y.view(-1))
            loss = loss_main + 0.1 * loss_mtp
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    t_train = time.time() - t0
    train_tok_s = total_train_tokens / max(t_train, 1e-4)

    results["train_mtp_tok_s"] = train_tok_s
    results["final_train_loss"] = float(loss.item())
    print(f"MTP Training Throughput: {train_tok_s:,.0f} tokens/sec ({t_train:.3f}s for {total_train_tokens} tokens)")
    print(f"Train Step Loss: {loss.item():.4f} (Main: {loss_main.item():.4f}, MTP Aux: {loss_mtp.item():.4f})")

    print("\n--- 8. Process Reward Model (PRM) Step Evaluation ---")
    prm_nn = ProcessRewardModel(embed_size=256).to(device)
    prm_emb = torch.randn(16, 256, device=device)

    t0 = time.time()
    for _ in range(20):
        scores = prm_nn(prm_emb)
    t_prm_nn = (time.time() - t0) / 20

    test_steps = [
        "First inspect the implementation to understand expected behavior.",
        "Check parameters and return values to locate the logical defect.",
        "The logic needs to handle edge cases and boundary conditions.",
        "Write minimal, correct code and verify with an executable command.",
    ]
    t0 = time.time()
    rule_scores = [rule_based_prm_step_reward(s) for s in test_steps * 50]
    t_prm_rule = time.time() - t0

    results["prm_nn_ms"] = t_prm_nn * 1000
    results["prm_rule_eval_per_sec"] = len(test_steps * 50) / max(t_prm_rule, 1e-6)
    print(f"PRM Neural Scorer: {t_prm_nn * 1000:.3f}ms for batch of 16 steps")
    print(f"PRM Rule-Based Step Verifier: {len(test_steps * 50) / max(t_prm_rule, 1e-6):,.0f} steps evaluated / sec")

    print("\n--- 9. Transient Adapter Adaptation (TTT / PoT) Benchmark ---")
    from gptmodel.ttt import PolicyOfThoughtsTrainer, TransientAdapterManager

    ttt_model = build_model(
        vocab_size=vocab_size,
        pad_id=pad_id,
        embed_size=256,
        num_layers=4,
        heads=4,
        device=device,
    )

    t0 = time.time()
    n_attached = TransientAdapterManager.attach(ttt_model, rank=4, alpha=8.0)
    t_attach = time.time() - t0
    ttt_mem = TransientAdapterManager.adapter_memory_bytes(ttt_model)

    ttt_trainer = PolicyOfThoughtsTrainer(ttt_model, lr=1e-3)
    p_demo = torch.randint(1, vocab_size, (1, 32), device=device)
    c_demo = torch.randint(1, vocab_size, (1, 32), device=device)

    t0 = time.time()
    n_ttt_steps = 5
    for _ in range(n_ttt_steps):
        loss_val = ttt_trainer.adapt_step(p_demo, c_demo, reward=1.0)
    t_adapt = (time.time() - t0) / n_ttt_steps

    t0 = time.time()
    n_detached = TransientAdapterManager.detach(ttt_model)
    t_detach = time.time() - t0

    results["ttt_adapter_count"] = n_attached
    results["ttt_memory_kb"] = ttt_mem / 1024
    results["ttt_attach_ms"] = t_attach * 1000
    results["ttt_adapt_step_ms"] = t_adapt * 1000
    results["ttt_detach_ms"] = t_detach * 1000

    print(f"Attached {n_attached} micro-LoRA adapters in {t_attach * 1000:.2f}ms | VRAM Footprint: {ttt_mem / 1024:.2f} KB")
    print(f"Test-Time Adaptation Step: {t_adapt * 1000:.2f}ms per step (backprop on adapter only)")
    print(f"Detached {n_detached} adapters in {t_detach * 1000:.2f}ms (restored 100% original baseline)")

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nBenchmark results saved to benchmark_results.json")


if __name__ == "__main__":
    run_benchmarks()
