import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
from gptmodel.bitnet import BitLinear, quantize_model_bitnet
from gptmodel.diffusion import MaskedDiffusionScheduler
from gptmodel.generation import generate_mtp_speculative
from gptmodel.grpo import ProcessRewardModel, prm_think_reward, rule_based_prm_step_reward
from gptmodel.model import build_model
from gptmodel.prefix_cache import RadixAttentionCache
from gptmodel.tokenizer import Tokenizer
from gptmodel.transplant import map_donor_keys
from gptmodel.xgrammar import GrammarLogitsProcessor, JsonGrammar, ToolCallGrammar


def test_mtp():
    m = build_model(
        vocab_size=100,
        pad_id=0,
        embed_size=64,
        num_layers=2,
        heads=4,
        kv_heads=2,
        num_mtp_depth=1,
    )
    x = torch.randint(0, 100, (2, 8))
    res = m(x, return_mtp=True)
    assert len(res) == 4
    logits, keys, values, mtp_logits = res
    assert logits.shape == (2, 8, 100)
    assert len(mtp_logits) == 1
    assert mtp_logits[0].shape == (2, 8, 100)


def test_duo_attention():
    duo_mask = [True, False, True, False]
    m = build_model(
        vocab_size=100,
        pad_id=0,
        embed_size=64,
        num_layers=2,
        heads=4,
        kv_heads=2,
        duo_heads_mask=duo_mask,
        duo_window_size=8,
        sink_tokens=2,
    )
    x = torch.randint(0, 100, (1, 12))
    l1, k1, v1 = m(x)
    assert l1.shape == (1, 12, 100)
    nxt = torch.randint(0, 100, (1, 1))
    l2, k2, v2 = m(nxt, past_keys=k1, past_values=v1)
    assert l2.shape == (1, 1, 100)


def test_radix_cache():
    cache = RadixAttentionCache(max_tokens=20)
    cache.insert([1, 2, 3, 4], None, None)
    m_len, _, _, node = cache.match_prefix([1, 2, 3, 5])
    assert m_len == 3
    cache.insert([1, 2, 3, 5], None, None)
    m_len2, _, _, _ = cache.match_prefix([1, 2, 3, 5, 6])
    assert m_len2 == 4
    cache.insert([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], None, None)
    assert cache.stats["evictions"] > 0 or cache.total_tokens <= 20


def test_bitnet():
    m = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=2)
    m = quantize_model_bitnet(m)
    has_bitlinear = any(isinstance(mod, BitLinear) for mod in m.modules())
    assert has_bitlinear
    x = torch.randint(0, 50, (1, 6))
    out, _, _ = m(x)
    assert out.shape == (1, 6, 50)


def test_xgrammar():
    g = ToolCallGrammar(valid_tools=["read_file", "edit_file"])
    assert g.is_valid_prefix('{"type":')
    assert not g.is_valid_prefix('hello')
    assert g.is_complete('{"type": "tool", "tool": "read_file", "arguments": {}}')
    assert g.is_complete('{"type": "final", "content": "all done"}')
    assert not g.is_complete('{"type": "tool", "tool": "unknown_tool", "arguments": {}}')
    assert not g.is_complete('{"type": "invalid"}')


def test_prm():
    prm = ProcessRewardModel(embed_size=32)
    x = torch.randn(2, 4, 32)
    scores = prm(x)
    assert scores.shape == (2, 4, 1)
    assert (scores >= 0.0).all() and (scores <= 1.0).all()

    s1 = rule_based_prm_step_reward("First inspect file contents and check logic.")
    s2 = rule_based_prm_step_reward("bad")
    assert s1 > s2

    th = "Step 1: Check inputs.\n\nStep 2: Verify syntax with tests."
    assert prm_think_reward(th) > 0.5


def test_transplant():
    fake = {
        "model.embed_tokens.weight": torch.randn(80, 32),
        "model.norm.weight": torch.randn(32),
        "lm_head.weight": torch.randn(80, 32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(32, 32),
        "model.layers.1.self_attn.q_proj.weight": torch.randn(32, 32),
        "model.layers.2.self_attn.q_proj.weight": torch.randn(32, 32),
    }
    mapped, n = map_donor_keys(fake, layer_slice=[0, 2])
    assert n == 2
    assert "token_embedding.weight" in mapped
    assert "norm.weight" in mapped
    assert "fc_out.weight" in mapped
    assert "blocks.0.self_attention.queries.weight" in mapped
    assert "blocks.1.self_attention.queries.weight" in mapped


def test_diffusion():
    m = build_model(vocab_size=40, pad_id=0, embed_size=32, num_layers=2, heads=2, causal=False)
    sched = MaskedDiffusionScheduler(mask_token_id=0, total_steps=4)
    x = torch.randint(1, 40, (1, 8))
    x_t, mask = sched.q_sample(x, step=2)
    assert x_t.shape == (1, 8)
    infilled = sched.generate_infill(m, prefix_tokens=[5, 6], suffix_tokens=[7, 8], infill_len=3, steps=3)
    assert len(infilled) == 7
    assert infilled[:2] == [5, 6]
    assert infilled[-2:] == [7, 8]


if __name__ == "__main__":
    test_mtp()
    test_duo_attention()
    test_radix_cache()
    test_bitnet()
    test_xgrammar()
    test_prm()
    test_transplant()
    test_diffusion()
    print("all breakthrough tests passed")
