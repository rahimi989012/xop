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
                    elif sub == "mlp.gate_proj.weight":
                        mapped[f"blocks.{dst_layer}.feed_forward.w1.weight"] = v
                    elif sub == "mlp.down_proj.weight":
                        mapped[f"blocks.{dst_layer}.feed_forward.w2.weight"] = v
                    elif sub == "mlp.up_proj.weight":
                        mapped[f"blocks.{dst_layer}.feed_forward.w3.weight"] = v
                    elif sub in ("input_layernorm.weight", "ln_1.weight"):
                        mapped[f"blocks.{dst_layer}.norm1.weight"] = v
                    elif sub in ("post_attention_layernorm.weight", "ln_2.weight"):
                        mapped[f"blocks.{dst_layer}.norm2.weight"] = v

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

    embed_w = mapped_state.get("token_embedding.weight")
    vocab_size = embed_w.size(0) if embed_w is not None else 32000
    embed_size = embed_w.size(1) if embed_w is not None else 512

    config = {
        "vocab_size": vocab_size,
        "pad_id": 0,
        "embed_size": embed_size,
        "num_layers": n_layers,
        "heads": 8,
        "dropout": 0.1,
        "max_length": 2048,
    }

    if extra_config:
        config.update(extra_config)

    save_dict = {
        **config,
        "model_state_dict": mapped_state,
    }

    torch.save(save_dict, str(out_path))
    return config
