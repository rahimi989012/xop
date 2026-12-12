import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
from safetensors.torch import load_file, safe_open

from gptmodel.core.checkpoint import save_state_dict_safetensors

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)


def _load_ckpt_weights_and_config(path):
    p = Path(path)
    st_path = p / "model.safetensors" if p.is_dir() else p
    with safe_open(str(st_path), framework="pt") as f:
        meta = f.metadata() or {}
        if "config" in meta:
            cfg = json.loads(meta["config"])
        else:
            cfg_p = st_path.parent / "config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    sd = load_file(str(st_path), device="cpu")
    return sd, cfg, st_path.parent


def _slerp_tensor(t0, t1, t, eps=1e-7):
    a = t0.float()
    b = t1.float()
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    a_norm = a_flat.norm()
    b_norm = b_flat.norm()
    if a_norm < eps or b_norm < eps:
        return ((1.0 - t) * a + t * b).to(t0.dtype)
    dot = torch.dot(a_flat / a_norm, b_flat / b_norm).clamp(-1.0, 1.0)
    if dot.abs() > 0.9995:
        return ((1.0 - t) * a + t * b).to(t0.dtype)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    w0 = torch.sin((1.0 - t) * omega) / sin_omega
    w1 = torch.sin(t * omega) / sin_omega
    return (w0 * a + w1 * b).to(t0.dtype)


def _trim_top_k(delta, density):
    if density >= 1.0:
        return delta
    if density <= 0.0:
        return torch.zeros_like(delta)
    flat = delta.abs().reshape(-1)
    k = max(1, int(round(flat.numel() * density)))
    if k >= flat.numel():
        return delta
    thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
    return torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))


def _ties_merge_tensors(base_t, tensors, weights, density):
    base_f = base_t.float()
    trimmed = [_trim_top_k(t.float() - base_f, density) for t in tensors]
    weighted_sum = torch.zeros_like(base_f)
    for w, d in zip(weights, trimmed):
        weighted_sum = weighted_sum + w * d
    elected_sign = torch.sign(weighted_sum)

    acc = torch.zeros_like(base_f)
    w_acc = torch.zeros_like(base_f)
    for w, d in zip(weights, trimmed):
        agree = (torch.sign(d) == elected_sign) & (d != 0)
        acc = acc + torch.where(agree, w * d, torch.zeros_like(d))
        w_acc = w_acc + torch.where(agree, torch.full_like(d, w), torch.zeros_like(d))
    merged_delta = torch.where(w_acc > 0, acc / w_acc.clamp(min=1e-8), torch.zeros_like(acc))
    return (base_f + merged_delta).to(base_t.dtype)


def _dare_merge_tensors(base_t, tensors, weights, density, gen):
    base_f = base_t.float()
    keep_p = max(min(float(density), 1.0), 1e-4)
    acc = torch.zeros_like(base_f)
    for w, t in zip(weights, tensors):
        delta = t.float() - base_f
        mask = (torch.rand(delta.shape, generator=gen, dtype=torch.float32) < keep_p).float()
        acc = acc + w * (delta * mask / keep_p)
    return (base_f + acc).to(base_t.dtype)


def merge_checkpoints(
    checkpoint_paths,
    out_dir,
    method="slerp",
    weights=None,
    base_path=None,
    density=0.5,
    dtype=None,
    seed=42,
):
    if len(checkpoint_paths) < 2:
        raise ValueError("Provide at least two checkpoints to merge")
    if method == "slerp" and len(checkpoint_paths) != 2:
        raise ValueError("SLERP requires exactly two checkpoints")
    if method in ("ties", "dare") and not base_path:
        raise ValueError(f"Method {method} requires --base checkpoint")

    loaded = [_load_ckpt_weights_and_config(p) for p in checkpoint_paths]
    sds = [x[0] for x in loaded]
    cfg = dict(loaded[0][1])
    tok_src = loaded[0][2]

    if weights is None:
        norm_w = [1.0 / len(sds)] * len(sds)
    else:
        if len(weights) != len(sds):
            raise ValueError("Number of weights must match number of checkpoints")
        s = sum(weights)
        norm_w = [float(w) / s for w in weights]

    base_sd = _load_ckpt_weights_and_config(base_path)[0] if base_path else None
    gen = torch.Generator().manual_seed(seed)

    merged = {}
    keys = list(sds[0].keys())
    for k in keys:
        if not all(k in sd for sd in sds):
            continue
        t_list = [sd[k] for sd in sds]
        if not t_list[0].is_floating_point():
            merged[k] = t_list[0]
            continue

        if method == "linear":
            acc = torch.zeros_like(t_list[0], dtype=torch.float32)
            for w, t in zip(norm_w, t_list):
                acc = acc + w * t.float()
            out_t = acc.to(t_list[0].dtype)
        elif method == "slerp":
            out_t = _slerp_tensor(t_list[0], t_list[1], norm_w[1])
        elif method == "ties":
            out_t = _ties_merge_tensors(base_sd[k], t_list, norm_w, density=density)
        elif method == "dare":
            out_t = _dare_merge_tensors(base_sd[k], t_list, norm_w, density=density, gen=gen)
        else:
            raise ValueError(f"Unknown merge method: {method}")

        if dtype is not None and out_t.is_floating_point():
            out_t = out_t.to(dtype=dtype)
        merged[k] = out_t.contiguous()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_state_dict_safetensors(merged, cfg, str(out_path / "model.safetensors"))
    (out_path / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    for fn in _TOKENIZER_FILES:
        src = tok_src / fn
        if src.exists():
            shutil.copy2(str(src), str(out_path / fn))

    summary = {
        "method": method,
        "checkpoints": [str(p) for p in checkpoint_paths],
        "weights": norm_w,
        "base": str(base_path) if base_path else None,
        "density": density,
        "num_tensors": len(merged),
    }
    (out_path / "merge_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[merge_checkpoints] merged {len(sds)} checkpoints ({method}) -> {out_path}", flush=True)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method", choices=["linear", "slerp", "ties", "dare"], default="slerp")
    p.add_argument("--weights", nargs="*", type=float, default=None)
    p.add_argument("--base", default=None)
    p.add_argument("--density", type=float, default=0.5)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32", "keep"], default="keep")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "keep": None}
    merge_checkpoints(
        checkpoint_paths=args.checkpoints,
        out_dir=args.out_dir,
        method=args.method,
        weights=args.weights,
        base_path=args.base,
        density=args.density,
        dtype=dtype_map[args.dtype],
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
