import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
from safetensors.torch import load_file, safe_open, save_file

from gptmodel.core.checkpoint import unfuse_state_dict

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)
_BLOCK_KEY_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")


def map_gptmodel_to_hf_keys(state_dict, config):
    unfused = unfuse_state_dict(state_dict, config)
    hf_sd = {}

    emb = unfused.get("token_embedding.weight")
    lm_head = unfused.get("fc_out.weight")
    if emb is None and lm_head is not None:
        emb = lm_head

    tied = False
    if emb is not None:
        hf_sd["model.embed_tokens.weight"] = emb.contiguous()
        if lm_head is None or lm_head.data_ptr() == emb.data_ptr() or torch.equal(emb, lm_head):
            tied = True
        else:
            hf_sd["lm_head.weight"] = lm_head.contiguous()

    if "norm.weight" in unfused:
        hf_sd["model.norm.weight"] = unfused["norm.weight"].contiguous()

    sub_map = {
        "norm1.weight": "input_layernorm.weight",
        "norm2.weight": "post_attention_layernorm.weight",
        "self_attention.queries.weight": "self_attn.q_proj.weight",
        "self_attention.queries.bias": "self_attn.q_proj.bias",
        "self_attention.keys.weight": "self_attn.k_proj.weight",
        "self_attention.keys.bias": "self_attn.k_proj.bias",
        "self_attention.values.weight": "self_attn.v_proj.weight",
        "self_attention.values.bias": "self_attn.v_proj.bias",
        "self_attention.fc_out.weight": "self_attn.o_proj.weight",
        "self_attention.fc_out.bias": "self_attn.o_proj.bias",
        "self_attention.q_norm.weight": "self_attn.q_norm.weight",
        "self_attention.k_norm.weight": "self_attn.k_norm.weight",
        "feed_forward.w1.weight": "mlp.gate_proj.weight",
        "feed_forward.w2.weight": "mlp.up_proj.weight",
        "feed_forward.w3.weight": "mlp.down_proj.weight",
    }

    for k, v in unfused.items():
        m = _BLOCK_KEY_RE.match(k)
        if not m:
            continue
        idx = m.group(1)
        sub = m.group(2)
        if sub in sub_map:
            hf_sd[f"model.layers.{idx}.{sub_map[sub]}"] = v.contiguous()

    return hf_sd, tied


def build_hf_config(config, tied=True, dtype_str="bfloat16"):
    qk_norm = bool(config.get("qk_norm", True))
    qkv_bias = bool(config.get("qkv_bias", False))
    is_qwen3 = qk_norm and not qkv_bias
    heads = int(config["heads"])
    kv_heads = int(config.get("kv_heads") or heads)
    head_dim = int(config.get("head_dim") or (int(config["embed_size"]) // heads))
    inter = int(config.get("intermediate_size") or int(8 * int(config["embed_size"]) / 3))
    pad_id = int(config.get("pad_id", 151643))

    return {
        "architectures": ["Qwen3ForCausalLM" if is_qwen3 else "Qwen2ForCausalLM"],
        "model_type": "qwen3" if is_qwen3 else "qwen2",
        "vocab_size": int(config["vocab_size"]),
        "hidden_size": int(config["embed_size"]),
        "intermediate_size": inter,
        "num_hidden_layers": int(config["num_layers"]),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": int(config.get("max_length", 4096)),
        "rms_norm_eps": float(config.get("rms_norm_eps") or 1e-6),
        "rope_theta": float(config.get("rope_base", 1000000.0)),
        "tie_word_embeddings": bool(tied),
        "use_cache": True,
        "attention_bias": qkv_bias,
        "attention_dropout": 0.0,
        "bos_token_id": pad_id,
        "eos_token_id": 151645,
        "pad_token_id": pad_id,
        "torch_dtype": dtype_str,
    }


def _save_sharded_safetensors(hf_sd, out_dir, max_shard_gb=4.5):
    max_bytes = int(max_shard_gb * (1024 ** 3))
    total_bytes = sum(t.numel() * t.element_size() for t in hf_sd.values())
    if max_shard_gb <= 0 or total_bytes <= max_bytes:
        save_file(hf_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
        return ["model.safetensors"]

    shards = []
    cur = {}
    cur_bytes = 0
    for k, v in hf_sd.items():
        b = v.numel() * v.element_size()
        if cur and cur_bytes + b > max_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = v
        cur_bytes += b
    if cur:
        shards.append(cur)

    weight_map = {}
    files = []
    n_shards = len(shards)
    for idx, shard in enumerate(shards, 1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        save_file(shard, str(out_dir / fname), metadata={"format": "pt"})
        files.append(fname)
        for k in shard:
            weight_map[k] = fname

    index_obj = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    return files


def export_to_hf(checkpoint_path, out_dir, dtype=None, max_shard_gb=4.5):
    p = Path(checkpoint_path)
    st_path = p / "model.safetensors" if p.is_dir() else p
    src_dir = st_path.parent

    with safe_open(str(st_path), framework="pt") as f:
        meta = f.metadata() or {}
        if "config" in meta:
            cfg = json.loads(meta["config"])
        else:
            cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))

    sd = load_file(str(st_path), device="cpu")
    if dtype is not None:
        sd = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in sd.items()}

    hf_sd, tied = map_gptmodel_to_hf_keys(sd, cfg)
    sample_t = next(iter(hf_sd.values()))
    dtype_str = str(sample_t.dtype).replace("torch.", "")
    hf_cfg = build_hf_config(cfg, tied=tied, dtype_str=dtype_str)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    files = _save_sharded_safetensors(hf_sd, out_path, max_shard_gb=max_shard_gb)
    (out_path / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    (out_path / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": hf_cfg["bos_token_id"],
                "eos_token_id": [151645, 151643],
                "pad_token_id": hf_cfg["pad_token_id"],
                "do_sample": True,
                "temperature": 0.2,
                "top_p": 0.9,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    copied_tok = []
    for fn in _TOKENIZER_FILES:
        src = src_dir / fn
        if src.exists():
            shutil.copy2(str(src), str(out_path / fn))
            copied_tok.append(fn)

    print(
        f"[export_to_hf] exported {len(hf_sd)} tensors ({hf_cfg['architectures'][0]}) -> {out_path} ({len(files)} shard(s))",
        flush=True,
    )
    return {"config": hf_cfg, "files": files, "tokenizer_files": copied_tok}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32", "keep"], default="bf16")
    p.add_argument("--max-shard-gb", type=float, default=4.5)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "keep": None}
    export_to_hf(args.checkpoint, args.out_dir, dtype=dtype_map[args.dtype], max_shard_gb=args.max_shard_gb)


if __name__ == "__main__":
    main()
