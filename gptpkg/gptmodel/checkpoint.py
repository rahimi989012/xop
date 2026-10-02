import json

import torch
from safetensors.torch import load_model, safe_open, save_model

from .model import GPT


def model_config_dict(model, extra=None):
    config = {
        "vocab_size": model.token_embedding.num_embeddings,
        "pad_id": model.pad_id,
        "embed_size": model.embed_size,
        "num_layers": len(model.blocks),
        "heads": model.blocks[0].self_attention.heads,
        "kv_heads": model.blocks[0].self_attention.kv_heads,
        "dropout": model.blocks[0].dropout.p,
        "max_length": model.max_length,
        "use_checkpointing": model.use_checkpointing,
        "rope_scaling_factor": model.blocks[0].self_attention.rope.scaling_factor,
        "rope_scaling": getattr(model, "rope_scaling", None),
        "window_size": model.window_size,
        "sink_tokens": model.sink_tokens,
        "use_moe": model.blocks[0].use_moe,
        "num_experts": model.blocks[0].num_experts,
        "moe_top_k": model.blocks[0].moe_top_k,
    }

    if extra:
        config.update(extra)

    return config


def save_checkpoint(model, path, extra=None):
    config = model_config_dict(model, extra)

    torch.save({**config, "model_state_dict": model.state_dict()}, path)


def load_gpt_model(path, device):
    checkpoint = torch.load(path, map_location=device)

    loaded_model = GPT(
        vocab_size=checkpoint["vocab_size"],
        pad_id=checkpoint["pad_id"],
        embed_size=checkpoint["embed_size"],
        num_layers=checkpoint["num_layers"],
        heads=checkpoint["heads"],
        kv_heads=checkpoint.get("kv_heads"),
        dropout=checkpoint["dropout"],
        max_length=checkpoint["max_length"],
        use_checkpointing=checkpoint.get("use_checkpointing", False),
        rope_scaling_factor=checkpoint.get("rope_scaling_factor", 1.0),
        rope_scaling=checkpoint.get("rope_scaling"),
        window_size=checkpoint.get("window_size"),
        sink_tokens=checkpoint.get("sink_tokens", 0),
        use_moe=checkpoint.get("use_moe", False),
        num_experts=checkpoint.get("num_experts", 4),
        moe_top_k=checkpoint.get("moe_top_k", 2),
    )

    loaded_model.load_state_dict(checkpoint["model_state_dict"])

    loaded_model.fc_out.weight = loaded_model.token_embedding.weight

    return loaded_model.to(device).eval()


def save_model_safetensors(model, path, extra=None):
    config = model_config_dict(model, extra)

    save_model(model, path, metadata={"config": json.dumps(config)})


def load_gpt_model_safetensors(path, device):
    with safe_open(path, framework="pt") as f:
        config = json.loads(f.metadata()["config"])

    loaded_model = GPT(
        vocab_size=config["vocab_size"],
        pad_id=config["pad_id"],
        embed_size=config["embed_size"],
        num_layers=config["num_layers"],
        heads=config["heads"],
        kv_heads=config.get("kv_heads"),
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
    )

    loaded_model.fc_out.weight = loaded_model.token_embedding.weight

    load_model(loaded_model, path)

    return loaded_model.to(device).eval()
