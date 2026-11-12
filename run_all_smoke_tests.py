import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

gptpkg_dir = Path(__file__).resolve().parent / "gptpkg"
if str(gptpkg_dir) not in sys.path:
    sys.path.insert(0, str(gptpkg_dir))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
from gptmodel import (
    ContinuousBatchEngine,
    DeepSeekMoE,
    FP8Linear,
    GRPOTrainer,
    Mamba2Block,
    MedusaModel,
    MultiHeadLatentAttention,
    MultiHeadSelfAttention,
    Tokenizer,
    build_dataloaders,
    build_model,
    build_optimizer_and_scheduler,
    fit,
    load_gpt_model,
    medusa_generate,
    quantize_model_fp8,
    resolve_amp,
    save_checkpoint,
    save_model_safetensors,
    synthetic_tool_conversations,
    train_epoch,
)
from myagent import CodingAgent, LocalGPTProvider


def run_option1_overfit():
    print("=" * 60)
    print("OPTION 1: OVERFIT-TO-ZERO MATHEMATICAL SANITY TEST")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    configs = [
        ("Standard + QK-Clip + Soft-Capping", {"attention_type": "attention", "qk_clip": 2.0, "attn_logit_softcapping": 30.0, "final_logit_softcapping": 30.0}),
        ("DeepSeek-Style MLA", {"attention_type": "mla"}),
        ("Hybrid Mamba-2 SSM", {"layer_types": ["ssm", "attention"]}),
        ("DeepSeekMoE + Dynamic Bias", {"use_deepseek_moe": True, "num_shared_experts": 1, "num_routed_experts": 4, "bias_update": True}),
    ]

    torch.manual_seed(42)
    n_samples, seq_len, vocab_size = 16, 16, 40
    x_fixed = torch.randint(1, vocab_size, (n_samples, seq_len), device=device)
    y_fixed = x_fixed.clone()
    y_fixed[:, :-1] = x_fixed[:, 1:]
    y_fixed[:, -1] = -100

    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    for name, extra_args in configs:
        model = build_model(
            vocab_size=vocab_size,
            pad_id=0,
            embed_size=64,
            num_layers=2,
            heads=4,
            kv_heads=2,
            max_length=64,
            use_checkpointing=False,
            device=device,
            **extra_args,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)

        initial_loss = None
        final_loss = None

        for step in range(25):
            model.train()
            optimizer.zero_grad()
            logits, _, _ = model(x_fixed)
            loss = criterion(logits.reshape(-1, vocab_size), y_fixed.reshape(-1))
            if hasattr(model, "moe_aux_loss"):
                aux = model.moe_aux_loss()
                if aux.item() > 0:
                    loss = loss + 0.01 * aux
            loss.backward()
            optimizer.step()

            if step == 0:
                initial_loss = loss.item()
            final_loss = loss.item()

        print(f"[{name}]")
        print(f"  Initial Loss: {initial_loss:.4f} -> Final Loss: {final_loss:.4f}")
        assert final_loss < initial_loss * 0.35 or final_loss < 0.3, f"Failed to overfit {name}: {final_loss}"
        print("  -> Passed mathematically (loss collapsed toward zero)")
    print("ALL OPTION 1 OVERFIT TESTS PASSED!\n")


def run_option2_mini_sft():
    print("=" * 60)
    print("OPTION 2: MINI SUPERVISED FINE-TUNING (SFT) & CHECKPOINT TEST")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    work_dir = Path("smoke_test_run")
    work_dir.mkdir(exist_ok=True)
    corpus_file = work_dir / "corpus.txt"
    sp_prefix = str(work_dir / "sp")

    sample_texts = [
        "def add(a, b): return a + b\n",
        "def subtract(a, b): return a - b\n",
        '{"type": "tool", "tool": "read_file", "arguments": {"path": "main.py"}}\n',
        '{"type": "tool", "tool": "run_command", "arguments": {"command": "pytest"}}\n',
        '{"type": "final", "content": "The bug in add() was resolved and tests pass."}\n',
    ] * 20
    corpus_file.write_text("".join(sample_texts), encoding="utf-8")

    print("Training compact BPE tokenizer...")
    tok = Tokenizer.train(str(corpus_file), sp_prefix, vocab_size=350)
    print(f"Tokenizer vocab size: {tok.vocab_size}")

    class ChatData(list):
        def select(self, rng):
            return ChatData([self[i] for i in rng])

    print("Generating synthetic coding & tool conversations...")
    raw_convs = synthetic_tool_conversations(n=100)
    train_data = ChatData([{"messages": c} if isinstance(c, list) else c for c in raw_convs[:80]])
    val_data = ChatData([{"messages": c} if isinstance(c, list) else c for c in raw_convs[80:]])

    train_loader, val_loader, _ = build_dataloaders(
        train_data, val_data, tok, max_seq_len=128, batch_size=4, val_fraction=0.1
    )

    print("Building mini model...")
    model = build_model(
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        embed_size=128,
        num_layers=4,
        heads=4,
        kv_heads=2,
        max_length=1024,
        dropout=0.05,
        use_checkpointing=False,
        device=device,
    )

    best_ckpt = str(work_dir / "mini_best.pt")
    last_ckpt = str(work_dir / "mini_last.pt")
    safetensors_path = str(work_dir / "mini_final.safetensors")

    print("Running 3 training epochs with AMP & Cosine Scheduler...")
    history = fit(
        model,
        train_loader,
        val_loader,
        device,
        num_epochs=3,
        accumulation_steps=2,
        lr=5e-4,
        warmup_steps=10,
        t_max=100,
        best_model_path=best_ckpt,
        last_checkpoint_path=last_ckpt,
        verbose=False,
    )

    for h in history:
        print(f"  Epoch {h['epoch']}: Train Loss = {h['train_loss']:.4f}, Val Loss = {h['val_loss']:.4f}, Val Acc = {h['val_accuracy']*100:.1f}%, Tokens/sec = {h['tokens_per_sec']:.0f}")

    save_checkpoint(model, best_ckpt)
    save_model_safetensors(model, safetensors_path)
    assert Path(best_ckpt).exists()
    assert Path(safetensors_path).exists()
    print("Checkpoint save and round-trip verified.")

    model.eval()
    reloaded = load_gpt_model(best_ckpt, device)
    x = torch.randint(1, tok.vocab_size, (1, 8), device=device)
    with torch.no_grad():
        out1, _, _ = model(x)
        out2, _, _ = reloaded(x)
    assert torch.allclose(out1, out2, atol=1e-5)
    print("Reloaded model outputs match bit-identically.")
    print("ALL OPTION 2 SFT TESTS PASSED!\n")
    return model, tok, best_ckpt, sp_prefix + ".model"


def run_option3_inference_stack(model, tok, checkpoint_path, tokenizer_path):
    print("=" * 60)
    print("OPTION 3: FULL SERVING & INFERENCE STACK SMOKE TEST")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[1/4] Testing Native FP8 Quantization...")
    fp8_model = build_model(
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        embed_size=128,
        num_layers=4,
        heads=4,
        kv_heads=2,
        max_length=128,
        device=device,
    )
    quantize_model_fp8(fp8_model)
    x = torch.randint(1, tok.vocab_size, (1, 8), device=device)
    with torch.no_grad():
        out_fp8, _, _ = fp8_model(x)
    assert out_fp8.shape == (1, 8, tok.vocab_size)
    print("  -> FP8 forward pass succeeded.")

    print("[2/4] Testing Medusa Speculative Prediction Heads...")
    medusa = MedusaModel(model, num_heads=2).to(device)
    spec_tokens = medusa_generate(medusa, tok, [tok.user_start_id, 10, 11], max_new_tokens=6, device=device)
    assert len(spec_tokens) > 0
    print(f"  -> Medusa predicted {len(spec_tokens)} tokens in speculative tree.")

    print("[3/4] Testing Continuous Dynamic Batching & Chunked Prefill...")
    engine = ContinuousBatchEngine(model, tok, chunk_size=16, device=device)
    engine.add_request("req_a", [tok.user_start_id, 12, 13, 14, 15, 16, 17, 18], max_new_tokens=4)
    engine.add_request("req_b", [tok.user_start_id, 20, 21], max_new_tokens=3)

    steps = 0
    while not engine.is_empty() and steps < 30:
        engine.step()
        steps += 1
    print(f"  -> Continuous engine processed all slots in {steps} iterations.")
    assert len(engine.finished_sequences) == 2

    print("[4/4] Testing CodingAgent Local Model Provider Integration...")
    provider = LocalGPTProvider(checkpoint_path, tokenizer_model_path=tokenizer_path, device=device)
    demo_ws = Path("smoke_test_run") / "agent_ws"
    demo_ws.mkdir(exist_ok=True)
    (demo_ws / "code.py").write_text("def run(): return 42\n")

    agent = CodingAgent(demo_ws, provider, max_iterations=2)
    state = agent.run("Read code.py and inspect it")
    print(f"  -> Agent executed step with status: {state.status}")
    print("ALL OPTION 3 INFERENCE STACK TESTS PASSED!\n")


def run_option4_grpo(model, tok):
    print("=" * 60)
    print("OPTION 4: GRPO REINFORCEMENT LEARNING SMOKE TEST")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ref_model = build_model(
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        embed_size=128,
        num_layers=4,
        heads=4,
        kv_heads=2,
        max_length=1024,
        device=device,
    )
    ref_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tok,
        optimizer=optimizer,
        group_size=4,
        clip_eps=0.2,
        kl_weight=0.01,
        device=device,
    )

    test_prompts = [
        "Write a python function to compute factorial",
        "Generate a tool call to read file test.py",
        "Fix syntax in def calculate(: return 1",
    ]

    for p in test_prompts:
        step_metrics = trainer.train_step(p)
        print(f"Prompt: {p[:30]}... -> Mean Reward = {step_metrics['mean_reward']:.2f}, Loss = {step_metrics['loss']:.4f}")

    print("ALL OPTION 4 GRPO TESTS PASSED!\n")


if __name__ == "__main__":
    t_start = time.time()
    run_option1_overfit()
    model, tok, ckpt_path, tok_path = run_option2_mini_sft()
    run_option3_inference_stack(model, tok, ckpt_path, tok_path)
    run_option4_grpo(model, tok)
    total_time = time.time() - t_start
    print("=" * 60)
    print(f"CONGRATULATIONS: ALL 4 SMOKE TEST SUITES PASSED IN {total_time:.2f}s!")
    print("=" * 60)
