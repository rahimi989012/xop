import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel import (
    GPT,
    ContinuousBatchEngine,
    DeepSeekMoE,
    FP8Linear,
    GRPOTrainer,
    Mamba2Block,
    MedusaModel,
    MultiHeadLatentAttention,
    MultiHeadSelfAttention,
    build_model,
    compute_group_advantages,
    grpo_loss,
    medusa_generate,
    quantize_model_fp8,
    rule_based_json_reward,
    rule_based_syntax_reward,
)


def test_mla():
    layer = MultiHeadLatentAttention(embed_size=64, heads=4, qk_clip=2.0, attn_logit_softcapping=30.0)
    x = torch.randn(2, 10, 64)
    out, k, v = layer(x)
    assert out.shape == (2, 10, 64)

    x_step = torch.randn(2, 1, 64)
    out_step, k_step, v_step = layer(x_step, past_key=k, past_value=v)
    assert out_step.shape == (2, 1, 64)
    assert k_step.size(1) == 11


def test_mamba2():
    layer = Mamba2Block(embed_size=64, d_state=16, d_conv=4)
    x = torch.randn(2, 8, 64)
    out, conv_st, h = layer(x)
    assert out.shape == (2, 8, 64)

    x_step = torch.randn(2, 1, 64)
    out_step, conv_st2, h2 = layer(x_step, past_key=conv_st, past_value=h)
    assert out_step.shape == (2, 1, 64)


def test_deepseek_moe():
    moe = DeepSeekMoE(
        embed_size=64,
        hidden_dim=128,
        num_shared_experts=1,
        num_routed_experts=4,
        top_k=2,
        bias_update=True,
    )
    moe.train()
    x = torch.randn(2, 12, 64)
    out = moe(x)
    assert out.shape == (2, 12, 64)
    loss = moe.load_balancing_loss()
    assert loss.item() == 0.0


def test_fp8():
    model = build_model(vocab_size=100, pad_id=0, embed_size=64, num_layers=2, heads=4)
    quantize_model_fp8(model)
    x = torch.randint(1, 100, (2, 8))
    out, _, _ = model(x)
    assert out.shape == (2, 8, 100)


def test_medusa():
    class DummyTokenizer:
        eos_id = 2

    model = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=2)
    medusa = MedusaModel(model, num_heads=2)
    x = torch.randint(1, 50, (1, 6))
    out = medusa_generate(medusa, DummyTokenizer(), x, max_new_tokens=5)
    assert len(out) > 0


def test_continuous_batching():
    class DummyTokenizer:
        eos_id = 2

    model = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=2)
    engine = ContinuousBatchEngine(model, DummyTokenizer(), chunk_size=4)
    engine.add_request("req1", [10, 11, 12, 13, 14, 15, 16], max_new_tokens=3)
    engine.add_request("req2", [20, 21], max_new_tokens=2)

    steps = 0
    while not engine.is_empty() and steps < 20:
        engine.step()
        steps += 1
    assert "req1" in engine.finished_sequences or "req2" in engine.finished_sequences


def test_grpo():
    assert rule_based_syntax_reward("def foo():\n    return 42") == 1.0
    assert rule_based_syntax_reward("def broken(:") == 0.0
    assert rule_based_json_reward('{"type": "tool", "tool": "test"}') == 1.0
    assert rule_based_json_reward("not json") == 0.0

    adv = compute_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv.shape == (4,)
    assert adv[0] > adv[1]

    log_p = torch.tensor([0.1, -0.2])
    old_p = torch.tensor([0.1, -0.2])
    ref_p = torch.tensor([0.0, -0.1])
    loss = grpo_loss(log_p, old_p, ref_p, torch.tensor([1.0, -1.0]))
    assert loss.dim() == 0


if __name__ == "__main__":
    test_mla()
    test_mamba2()
    test_deepseek_moe()
    test_fp8()
    test_medusa()
    test_continuous_batching()
    test_grpo()
    print("all new tech tests passed")
