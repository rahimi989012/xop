import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gptmodel.core.checkpoint import load_gpt_model, load_gpt_model_safetensors
from gptmodel.core.transplant import transplant_from_hf, transplant_weights


def _make_qwen3_sharded_donor(donor_dir):
    vocab = 128
    hidden = 64
    heads = 4
    kv_heads = 2
    head_dim = 24
    inter = 96
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    torch.manual_seed(7)
    shard1 = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(q_dim, hidden, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(kv_dim, hidden, dtype=torch.bfloat16),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(kv_dim, hidden, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(hidden, q_dim, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_norm.weight": torch.full((head_dim,), 1.5, dtype=torch.bfloat16),
        "model.layers.0.self_attn.k_norm.weight": torch.full((head_dim,), 0.75, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.randn(hidden, inter, dtype=torch.bfloat16),
    }
    shard2 = {
        "model.layers.1.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.1.post_attention_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "model.layers.1.self_attn.q_proj.weight": torch.randn(q_dim, hidden, dtype=torch.bfloat16),
        "model.layers.1.self_attn.k_proj.weight": torch.randn(kv_dim, hidden, dtype=torch.bfloat16),
        "model.layers.1.self_attn.v_proj.weight": torch.randn(kv_dim, hidden, dtype=torch.bfloat16),
        "model.layers.1.self_attn.o_proj.weight": torch.randn(hidden, q_dim, dtype=torch.bfloat16),
        "model.layers.1.self_attn.q_norm.weight": torch.full((head_dim,), 1.25, dtype=torch.bfloat16),
        "model.layers.1.self_attn.k_norm.weight": torch.full((head_dim,), 0.5, dtype=torch.bfloat16),
        "model.layers.1.mlp.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.layers.1.mlp.up_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.layers.1.mlp.down_proj.weight": torch.randn(hidden, inter, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }

    save_file(shard1, str(donor_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(donor_dir / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (donor_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    (donor_dir / "config.json").write_text(
        json.dumps({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 40960,
            "bos_token_id": 1,
            "tie_word_embeddings": True,
        }),
        encoding="utf-8",
    )
    (donor_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (donor_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return shard1, shard2


def test_qwen3_sharded_transplant_safetensors_and_pt():
    with tempfile.TemporaryDirectory() as td:
        donor_dir = Path(td) / "donor_qwen3"
        donor_dir.mkdir()
        shard1, _ = _make_qwen3_sharded_donor(donor_dir)

        out_dir = Path(td) / "out_st"
        cfg = transplant_from_hf(str(donor_dir), out_dir, max_context=4096, dtype=torch.bfloat16)
        assert cfg["head_dim"] == 24
        assert cfg["qk_norm"] is True
        assert cfg["qkv_bias"] is False
        assert cfg["rms_norm_eps"] == 1e-6
        assert cfg["max_length"] == 4096
        assert (out_dir / "model.safetensors").exists()
        assert (out_dir / "config.json").exists()
        assert (out_dir / "tokenizer.json").exists()

        model_st = load_gpt_model_safetensors(out_dir, torch.device("cpu"))
        assert model_st.token_embedding.weight.dtype == torch.bfloat16
        assert model_st.blocks[0].self_attention.head_dim == 24
        assert model_st.blocks[0].self_attention.q_dim == 96
        assert model_st.blocks[0].self_attention.queries.out_features == 96
        assert model_st.blocks[0].self_attention.fc_out.in_features == 96
        assert torch.allclose(model_st.blocks[0].self_attention.q_norm.weight, shard1["model.layers.0.self_attn.q_norm.weight"])
        assert torch.allclose(model_st.blocks[0].self_attention.k_norm.weight, shard1["model.layers.0.self_attn.k_norm.weight"])
        assert model_st.norm.eps == 1e-6

        x = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
        logits, past_k, past_v = model_st(x)
        assert logits.shape == (1, 4, 128)
        logits_next, _, _ = model_st(torch.tensor([[3]], dtype=torch.long), past_keys=past_k, past_values=past_v)
        assert logits_next.shape == (1, 1, 128)

        pt_path = Path(td) / "out.pt"
        transplant_weights(donor_dir, pt_path, max_context=2048, dtype=torch.bfloat16)
        model_pt = load_gpt_model(str(pt_path), torch.device("cpu"))
        logits_pt, _, _ = model_pt(x)
        assert torch.allclose(logits, logits_pt)


def test_hf_repo_resolution_calls_snapshot_download():
    with tempfile.TemporaryDirectory() as td:
        donor_dir = Path(td) / "cached_hf"
        donor_dir.mkdir()
        _make_qwen3_sharded_donor(donor_dir)
        out_dir = Path(td) / "out_hf"

        with patch("huggingface_hub.snapshot_download", return_value=str(donor_dir)) as mock_dl:
            cfg = transplant_from_hf("Qwen/Qwen3-4B", out_dir, max_context=4096)
            mock_dl.assert_called_once()
            assert mock_dl.call_args.kwargs["repo_id"] == "Qwen/Qwen3-4B"
            assert cfg["qk_norm"] is True
            assert (out_dir / "model.safetensors").exists()


if __name__ == "__main__":
    test_qwen3_sharded_transplant_safetensors_and_pt()
    test_hf_repo_resolution_calls_snapshot_download()
    print("all transplant tests passed")
