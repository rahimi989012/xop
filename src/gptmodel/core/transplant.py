import json
import re
from pathlib import Path

import torch


def map_donor_keys(donor_state_dict, layer_slice=None):
    mapped = {}
    total_layers = 0

    for k in donor_state_dict.keys():
        m = re.search(r"layers\.(\d+)\.", k)
        if m:
            total_layers = max(total_layers, int(m.group(1)) + 1)

    if layer_slice is None:
        layer_indices = list(range(total_layers))
    else:
        layer_indices = list(layer_slice)

    layer_map = {src: dst for dst, src in enumerate(layer_indices)}

    for k, v in donor_state_dict.items():
        if k in ("model.embed_tokens.weight", "embed_tokens.weight", "transformer.wte.weight"):
            mapped["token_embedding.weight"] = v
        elif k in ("model.norm.weight", "transformer.ln_f.weight"):
            mapped["norm.weight"] = v
        elif k in ("lm_head.weight",):
            mapped["fc_out.weight"] = v
        else:
            m = re.search(r"layers\.(\d+)\.(.+)", k)
            if m:
                src_layer = int(m.group(1))
                if src_layer in layer_map:
                    dst_layer = layer_map[src_layer]
                    sub = m.group(2)
                    if sub == "self_attn.q_proj.weight":
                        mapped[f"blocks.{dst_layer}.self_attention.queries.weight"] = v
                    elif sub == "self_attn.k_proj.weight":
                        mapped[f"blocks.{dst_layer}.self_attention.keys.weight"] = v
                    elif sub == "self_attn.v_proj.weight":
                        mapped[f"blocks.{dst_layer}.self_attention.values.weight"] = v
                    elif sub == "self_attn.o_proj.weight":
                        mapped[f"blocks.{dst_layer}.self_attention.fc_out.weight"] = v
                    elif sub == "self_attn.q_proj.bias":
                        mapped[f"blocks.{dst_layer}.self_attention.queries.bias"] = v
                    elif sub == "self_attn.k_proj.bias":
                        mapped[f"blocks.{dst_layer}.self_attention.keys.bias"] = v
                    elif sub == "self_attn.v_proj.bias":
                        mapped[f"blocks.{dst_layer}.self_attention.values.bias"] = v
                    elif sub == "self_attn.o_proj.bias":
                        mapped[f"blocks.{dst_layer}.self_attention.fc_out.bias"] = v
                    elif sub == "mlp.gate_proj.weight":
                        mapped[f"blocks.{dst_layer}.feed_forward.w1.weight"] = v
                    elif sub == "mlp.up_proj.weight":
                        mapped[f"blocks.{dst_layer}.feed_forward.w2.weight"] = v
                    elif sub == "mlp.down_proj.weight":
                        mapped[f"blocks.{dst_layer}.feed_forward.w3.weight"] = v
                    elif sub in ("input_layernorm.weight", "ln_1.weight"):
                        mapped[f"blocks.{dst_layer}.norm1.weight"] = v
                    elif sub in ("post_attention_layernorm.weight", "ln_2.weight"):
                        mapped[f"blocks.{dst_layer}.norm2.weight"] = v

    if "fc_out.weight" not in mapped and "token_embedding.weight" in mapped:
        mapped["fc_out.weight"] = mapped["token_embedding.weight"]

    return mapped, len(layer_indices)


def transplant_weights(donor_path, out_path, layer_slice=None, extra_config=None):
    p = Path(donor_path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        donor_state = load_file(str(p))
    else:
        loaded = torch.load(str(p), map_location="cpu")
        donor_state = loaded.get("model_state_dict", loaded)

    mapped_state, n_layers = map_donor_keys(donor_state, layer_slice=layer_slice)

    cfg_file = p.parent / "config.json"
    donor_cfg = {}
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            donor_cfg = json.load(f)

    embed_w = mapped_state.get("token_embedding.weight")
    vocab_size = donor_cfg.get("vocab_size", embed_w.size(0) if embed_w is not None else 32000)
    embed_size = donor_cfg.get("hidden_size", embed_w.size(1) if embed_w is not None else 512)
    heads = donor_cfg.get("num_attention_heads", 8)
    kv_heads = donor_cfg.get("num_key_value_heads", heads)
    intermediate_size = donor_cfg.get("intermediate_size", int(8 * embed_size / 3))
    max_length = donor_cfg.get("max_position_embeddings", 2048)
    pad_id = donor_cfg.get("pad_token_id", 0)
    if pad_id is None:
        pad_id = 151643

    has_qkv_bias = any(".self_attention.queries.bias" in k for k in mapped_state)
    has_attn_out_bias = any(".self_attention.fc_out.bias" in k for k in mapped_state)
    rope_base = float(donor_cfg.get("rope_theta", 1000000.0))

    config = {
        "vocab_size": vocab_size,
        "pad_id": pad_id,
        "embed_size": embed_size,
        "num_layers": n_layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "intermediate_size": intermediate_size,
        "qkv_bias": has_qkv_bias,
        "attn_out_bias": has_attn_out_bias,
        "qk_norm": False,
        "rope_base": rope_base,
        "rope_interleaved": False,
        "scale_embeddings": False,
        "dropout": 0.0,
        "max_length": min(max_length, 4096),
    }

    if extra_config:
        config.update(extra_config)

    save_dict = {
        **config,
        "model_state_dict": mapped_state,
    }

    torch.save(save_dict, str(out_path))
    return config
