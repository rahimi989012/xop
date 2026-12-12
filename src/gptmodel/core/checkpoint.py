import json
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file, save_model

from .model import GPT


def model_config_dict(model, extra=None):
    blk0 = getattr(model.blocks[0], "_orig_mod", model.blocks[0])
    attn0 = blk0.self_attention
    ff0 = blk0.feed_forward
    config = {
        "vocab_size": model.token_embedding.num_embeddings,
        "pad_id": model.pad_id,
        "embed_size": model.embed_size,
        "num_layers": len(model.blocks),
        "heads": getattr(attn0, "heads", 8),
        "kv_heads": getattr(attn0, "kv_heads", getattr(attn0, "heads", 8)),
        "head_dim": getattr(attn0, "head_dim", None),
        "rms_norm_eps": getattr(model, "rms_norm_eps", None),
        "dropout": blk0.dropout.p,
        "max_length": model.max_length,
        "use_checkpointing": model.use_checkpointing,
        "rope_scaling_factor": attn0.rope.scaling_factor if hasattr(attn0, "rope") else 1.0,
        "rope_scaling": getattr(model, "rope_scaling", None),
        "window_size": model.window_size,
        "sink_tokens": model.sink_tokens,
        "use_moe": blk0.use_moe,
        "num_experts": blk0.num_experts,
        "moe_top_k": blk0.moe_top_k,
        "qkv_bias": (
            (attn0.qkv_proj.bias is not None)
            if getattr(attn0, "qkv_proj", None) is not None
            else ((attn0.queries.bias is not None) if getattr(attn0, "queries", None) is not None else False)
        ),
        "attn_out_bias": (attn0.fc_out.bias is not None) if hasattr(attn0, "fc_out") else False,
        "qk_norm": getattr(attn0, "qk_norm", True),
        "intermediate_size": (
            ff0.hidden_dim
            if hasattr(ff0, "hidden_dim")
            else (ff0.w1.out_features if getattr(ff0, "w1", None) is not None else None)
        ),
        "rope_base": attn0.rope.base if hasattr(attn0, "rope") else 10000,
        "rope_interleaved": attn0.rope.interleaved if hasattr(attn0, "rope") else True,
        "scale_embeddings": getattr(model, "scale_embeddings", True),
    }

    if extra:
        config.update(extra)

    return config


def _build_from_config(config):
    return GPT(
        vocab_size=config["vocab_size"],
        pad_id=config["pad_id"],
        embed_size=config["embed_size"],
        num_layers=config["num_layers"],
        heads=config["heads"],
        kv_heads=config.get("kv_heads"),
        head_dim=config.get("head_dim"),
        rms_norm_eps=config.get("rms_norm_eps"),
        dropout=config["dropout"],
        max_length=config["max_length"],
        use_checkpointing=config.get("use_checkpointing", False),
        rope_scaling_factor=config.get("rope_scaling_factor", 1.0),
        rope_scaling=config.get("rope_scaling"),
        window_size=config.get("window_size"),
        sink_tokens=config.get("sink_tokens", 0),
        use_moe=config.get("use_moe", False),
        num_experts=config.get("num_experts", 4),
        moe_top_k=config.get("moe_top_k", 2),
        qkv_bias=config.get("qkv_bias", False),
        attn_out_bias=config.get("attn_out_bias", False),
        qk_norm=config.get("qk_norm", True),
        intermediate_size=config.get("intermediate_size"),
        rope_base=config.get("rope_base", 10000),
        rope_interleaved=config.get("rope_interleaved", True),
        scale_embeddings=config.get("scale_embeddings", True),
    )


def save_checkpoint(model, path, extra=None):
    config = model_config_dict(model, extra)

    torch.save({**config, "model_state_dict": model.state_dict()}, path)


def load_gpt_model(path, device):
    checkpoint = torch.load(path, map_location="cpu")

    loaded_model = _build_from_config(checkpoint)

    sd = checkpoint["model_state_dict"]
    emb_w = sd.get("token_embedding.weight")
    if emb_w is not None and emb_w.dtype != loaded_model.token_embedding.weight.dtype:
        loaded_model = loaded_model.to(dtype=emb_w.dtype)

    loaded_model.load_state_dict(sd)

    loaded_model.fc_out.weight = loaded_model.token_embedding.weight

    return loaded_model.to(device).eval()


def unfuse_state_dict(state_dict, config):
    heads = int(config["heads"])
    kv_heads = int(config.get("kv_heads") or heads)
    head_dim = int(config.get("head_dim") or (int(config["embed_size"]) // heads))
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    out = {}
    for k, v in state_dict.items():
        nk = k.replace("._orig_mod.", ".")
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod."):]
        if nk.endswith(".self_attention.qkv_proj.weight"):
            pref = nk[: -len("qkv_proj.weight")]
            wq, wk, wv = v.detach().split((q_dim, kv_dim, kv_dim), dim=0)
            out[pref + "queries.weight"] = wq.contiguous()
            out[pref + "keys.weight"] = wk.contiguous()
            out[pref + "values.weight"] = wv.contiguous()
        elif nk.endswith(".self_attention.qkv_proj.bias"):
            pref = nk[: -len("qkv_proj.bias")]
            bq, bk, bv = v.detach().split((q_dim, kv_dim, kv_dim), dim=0)
            out[pref + "queries.bias"] = bq.contiguous()
            out[pref + "keys.bias"] = bk.contiguous()
            out[pref + "values.bias"] = bv.contiguous()
        elif nk.endswith(".feed_forward.gate_up_proj.weight"):
            pref = nk[: -len("gate_up_proj.weight")]
            w1, w2 = v.detach().chunk(2, dim=0)
            out[pref + "w1.weight"] = w1.contiguous()
            out[pref + "w2.weight"] = w2.contiguous()
        else:
            out[nk] = v.detach().contiguous()
    return out


def save_state_dict_safetensors(state_dict, config, path):
    clean = unfuse_state_dict(state_dict, config)
    if "token_embedding.weight" in clean and "fc_out.weight" in clean:
        te = clean["token_embedding.weight"]
        fc = clean["fc_out.weight"]
        if te.data_ptr() == fc.data_ptr() or torch.equal(te, fc):
            clean.pop("token_embedding.weight")
    save_file(clean, str(path), metadata={"config": json.dumps(config)})


def save_model_safetensors(model, path, extra=None):
    config = model_config_dict(model, extra)
    sd = model.state_dict()
    needs_clean = any(
        ("_orig_mod" in k or ".qkv_proj." in k or ".gate_up_proj." in k)
        for k in sd.keys()
    )
    if needs_clean:
        save_state_dict_safetensors(sd, config, path)
        return
    save_model(model, path, metadata={"config": json.dumps(config)})


def load_gpt_model_safetensors(path, device):
    p = Path(path)
    if p.is_dir():
        p = p / "model.safetensors"
    with safe_open(str(p), framework="pt") as f:
        meta = f.metadata() or {}
        if "config" in meta:
            config = json.loads(meta["config"])
        else:
            cfg_p = p.parent / "config.json"
            with open(cfg_p, "r", encoding="utf-8") as cf:
                config = json.load(cf)

    sd = load_file(str(p), device="cpu")
    if "token_embedding.weight" not in sd and "fc_out.weight" in sd:
        sd["token_embedding.weight"] = sd["fc_out.weight"]
    elif "fc_out.weight" not in sd and "token_embedding.weight" in sd:
        sd["fc_out.weight"] = sd["token_embedding.weight"]

    loaded_model = _build_from_config(config)
    emb_w = sd.get("token_embedding.weight")
    if emb_w is not None and emb_w.dtype != loaded_model.token_embedding.weight.dtype:
        loaded_model = loaded_model.to(dtype=emb_w.dtype)

    loaded_model.load_state_dict(sd)
    loaded_model.fc_out.weight = loaded_model.token_embedding.weight

    return loaded_model.to(device).eval()
