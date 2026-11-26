import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from gptmodel.model import build_model
from gptmodel.moe import MoEFeedForward


def test_moe_forward_matches_manual_brute_force():
    torch.manual_seed(0)
    moe = MoEFeedForward(embed_size=8, hidden_dim=16, num_experts=4, top_k=2)
    moe.eval()

    x = torch.randn(1, 5, 8)
    out = moe(x)
    assert out.shape == x.shape

    x_flat = x.reshape(-1, 8)
    gate_probs = F.softmax(moe.gate(x_flat), dim=-1)
    top_w, top_idx = torch.topk(gate_probs, 2, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    for token in range(5):
        i1, i2 = top_idx[token].tolist()
        w1, w2 = top_w[token].tolist()
        e1 = moe.experts[i1](x_flat[token:token + 1])
        e2 = moe.experts[i2](x_flat[token:token + 1])
        manual = (e1 * w1 + e2 * w2).squeeze(0)
        got = out.reshape(-1, 8)[token]
        assert torch.allclose(manual, got, atol=1e-5)


def test_moe_top_k_weights_sum_to_one():
    torch.manual_seed(1)
    moe = MoEFeedForward(embed_size=8, hidden_dim=16, num_experts=4, top_k=2)
    moe(torch.randn(2, 6, 8))

    top_w = torch.topk(moe.last_gate_probs, 2, dim=-1).values
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    assert torch.allclose(top_w.sum(dim=-1), torch.ones(12))


def test_load_balancing_loss_penalizes_collapse():
    moe = MoEFeedForward(embed_size=8, hidden_dim=16, num_experts=4, top_k=2)

    collapsed = torch.zeros(100, 4)
    collapsed[:, 0] = 1.0
    moe.last_gate_probs = collapsed
    collapsed_loss = moe.load_balancing_loss()

    balanced = torch.full((100, 4), 0.25)
    moe.last_gate_probs = balanced
    balanced_loss = moe.load_balancing_loss()

    assert balanced_loss.item() < collapsed_loss.item()
    assert abs(balanced_loss.item() - 2.0) < 1e-5
    assert abs(collapsed_loss.item() - 4.0) < 1e-5


def test_moe_model_config_round_trips_through_checkpoint_dict():
    from gptmodel.checkpoint import model_config_dict

    model = build_model(
        vocab_size=30, pad_id=0, embed_size=16, num_layers=2, heads=2, kv_heads=1,
        max_length=32, use_checkpointing=False, use_moe=True, num_experts=3, moe_top_k=1,
    )
    config = model_config_dict(model)
    assert config["use_moe"] is True
    assert config["num_experts"] == 3
    assert config["moe_top_k"] == 1


def test_dense_model_config_reports_no_moe():
    from gptmodel.checkpoint import model_config_dict

    model = build_model(vocab_size=30, pad_id=0, embed_size=16, num_layers=2, heads=2, kv_heads=1, max_length=32, use_checkpointing=False)
    config = model_config_dict(model)
    assert config["use_moe"] is False


if __name__ == "__main__":
    test_moe_forward_matches_manual_brute_force()
    test_moe_top_k_weights_sum_to_one()
    test_load_balancing_loss_penalizes_collapse()
    test_moe_model_config_round_trips_through_checkpoint_dict()
    test_dense_model_config_reports_no_moe()
    print("all tests passed")
