import argparse
import json
import re
import shutil
from pathlib import Path

import torch

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)
_HF_ALLOW_PATTERNS = (
    "*.safetensors",
    "model.safetensors.index.json",
    "config.json",
    *_TOKENIZER_FILES,
)


def resolve_donor_path(donor_path, download_dir=None, token=None, revision=None):
    p = Path(donor_path)
    if p.exists():
        return p
    if isinstance(donor_path, str) and "/" in donor_path and not p.is_absolute():
        from huggingface_hub import snapshot_download

        local = snapshot_download(
            repo_id=donor_path,
            local_dir=str(download_dir) if download_dir else None,
            allow_patterns=list(_HF_ALLOW_PATTERNS),
            token=token,
            revision=revision,
        )
        return Path(local)
    raise FileNotFoundError(f"Donor path or Hugging Face repo not found: {donor_path}")


def load_donor_state_dict(donor_path):
    from safetensors.torch import load_file

    p = Path(donor_path)
    if p.is_dir():
        index_p = p / "model.safetensors.index.json"
        if index_p.exists():
            with open(index_p, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shards = sorted(set((idx.get("weight_map") or {}).values()))
            state = {}
            for shard in shards:
                state.update(load_file(str(p / shard), device="cpu"))
            return state
        st_files = sorted(p.glob("*.safetensors"))
        if st_files:
            state = {}
            for sf in st_files:
                state.update(load_file(str(sf), device="cpu"))
            return state
        for cand in (p / "pytorch_model.bin", *sorted(p.glob("*.pt"))):
            if cand.exists():
                loaded = torch.load(str(cand), map_location="cpu")
                return loaded.get("model_state_dict", loaded)
        raise FileNotFoundError(f"No weight files found in {p}")
    if p.suffix == ".safetensors":
        return load_file(str(p), device="cpu")
    loaded = torch.load(str(p), map_location="cpu")
    return loaded.get("model_state_dict", loaded)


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
                    elif sub == "self_attn.q_norm.weight":
                        mapped[f"blocks.{dst_layer}.self_attention.q_norm.weight"] = v
                    elif sub == "self_attn.k_norm.weight":
                        mapped[f"blocks.{dst_layer}.self_attention.k_norm.weight"] = v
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


def _copy_tokenizer_files(src_dir, dst_dir):
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in _TOKENIZER_FILES:
        src = Path(src_dir) / name
        if src.exists():
            shutil.copy2(str(src), str(dst / name))
            copied.append(name)
    return copied


def transplant_weights(
    donor_path,
    out_path,
    layer_slice=None,
    extra_config=None,
    download_dir=None,
    token=None,
    revision=None,
    max_context=4096,
    dtype=None,
    tokenizer_out_dir=None,
):
    resolved = resolve_donor_path(donor_path, download_dir=download_dir, token=token, revision=revision)
    donor_state = load_donor_state_dict(resolved)
    mapped_state, n_layers = map_donor_keys(donor_state, layer_slice=layer_slice)

    if dtype is not None:
        mapped_state = {
            k: (v.to(dtype=dtype) if v.is_floating_point() else v)
            for k, v in mapped_state.items()
        }

    src_dir = resolved if resolved.is_dir() else resolved.parent
    cfg_file = src_dir / "config.json"
    donor_cfg = {}
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            donor_cfg = json.load(f)

    embed_w = mapped_state.get("token_embedding.weight")
    vocab_size = donor_cfg.get("vocab_size", embed_w.size(0) if embed_w is not None else 32000)
    embed_size = donor_cfg.get("hidden_size", embed_w.size(1) if embed_w is not None else 512)
    heads = donor_cfg.get("num_attention_heads", 8)
    kv_heads = donor_cfg.get("num_key_value_heads", heads)
    head_dim = donor_cfg.get("head_dim")
    if head_dim is None:
        q_w = mapped_state.get("blocks.0.self_attention.queries.weight")
        if q_w is not None and heads:
            head_dim = q_w.size(0) // heads
    intermediate_size = donor_cfg.get("intermediate_size", int(8 * embed_size / 3))
    max_length = donor_cfg.get("max_position_embeddings", 2048)
    pad_id = donor_cfg.get("pad_token_id")
    if pad_id is None:
        pad_id = donor_cfg.get("bos_token_id", 151643)
    if pad_id is None:
        pad_id = 151643

    has_qkv_bias = any(".self_attention.queries.bias" in k for k in mapped_state)
    has_attn_out_bias = any(".self_attention.fc_out.bias" in k for k in mapped_state)
    has_qk_norm = any(".self_attention.q_norm.weight" in k for k in mapped_state)
    rope_base = float(donor_cfg.get("rope_theta", 1000000.0))
    rms_norm_eps = donor_cfg.get("rms_norm_eps")
    if rms_norm_eps is not None:
        rms_norm_eps = float(rms_norm_eps)

    config = {
        "vocab_size": int(vocab_size),
        "pad_id": int(pad_id),
        "embed_size": int(embed_size),
        "num_layers": int(n_layers),
        "heads": int(heads),
        "kv_heads": int(kv_heads),
        "head_dim": int(head_dim) if head_dim is not None else None,
        "intermediate_size": int(intermediate_size),
        "qkv_bias": has_qkv_bias,
        "attn_out_bias": has_attn_out_bias,
        "qk_norm": has_qk_norm,
        "rms_norm_eps": rms_norm_eps,
        "rope_base": rope_base,
        "rope_interleaved": False,
        "scale_embeddings": False,
        "dropout": 0.0,
        "max_length": min(int(max_length), int(max_context)) if max_context else int(max_length),
    }

    if extra_config:
        config.update(extra_config)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix == ".safetensors":
        from safetensors.torch import save_file

        tensors = {k: v.contiguous() for k, v in mapped_state.items()}
        if "token_embedding.weight" in tensors and "fc_out.weight" in tensors:
            if tensors["token_embedding.weight"].data_ptr() == tensors["fc_out.weight"].data_ptr() or torch.equal(
                tensors["token_embedding.weight"], tensors["fc_out.weight"]
            ):
                tensors.pop("token_embedding.weight")
        save_file(tensors, str(out_p), metadata={"config": json.dumps(config)})
        with open(out_p.parent / "config.json", "w", encoding="utf-8") as cf:
            json.dump(config, cf, indent=2)
    else:
        save_dict = {
            **config,
            "model_state_dict": mapped_state,
        }
        torch.save(save_dict, str(out_p))

    if tokenizer_out_dir is not None:
        _copy_tokenizer_files(src_dir, tokenizer_out_dir)

    return config


def transplant_from_hf(
    repo_id,
    out_dir,
    filename="model.safetensors",
    layer_slice=None,
    extra_config=None,
    download_dir=None,
    token=None,
    revision=None,
    max_context=4096,
    dtype=torch.bfloat16,
):
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    return transplant_weights(
        repo_id,
        out_root / filename,
        layer_slice=layer_slice,
        extra_config=extra_config,
        download_dir=download_dir,
        token=token,
        revision=revision,
        max_context=max_context,
        dtype=dtype,
        tokenizer_out_dir=out_root,
    )


def main():
    parser = argparse.ArgumentParser(prog="python -m gptmodel.core.transplant")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--filename", default="model.safetensors")
    parser.add_argument("--download-dir", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32", "keep"], default="bf16")
    args = parser.parse_args()

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "keep": None,
    }
    cfg = transplant_from_hf(
        args.source,
        args.out_dir,
        filename=args.filename,
        download_dir=args.download_dir,
        token=args.token,
        revision=args.revision,
        max_context=args.max_context,
        dtype=dtype_map[args.dtype],
    )
    print(json.dumps(cfg, indent=2), flush=True)


if __name__ == "__main__":
    main()
