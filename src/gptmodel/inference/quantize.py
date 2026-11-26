import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitnet import BitLinear, quantize_model_bitnet
from ..core.model import GPT


class QuantizedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, dtype=torch.float32):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.register_buffer(
            "weight_int8",
            torch.zeros((out_features, in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "scale",
            torch.ones((out_features, 1), dtype=dtype),
        )

        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((out_features,), dtype=dtype),
            )
        else:
            self.bias = None

    def dequantized_weight(self, dtype=None):
        dtype = dtype or self.scale.dtype
        return self.weight_int8.to(dtype) * self.scale.to(dtype)

    def forward(self, x):
        w = self.dequantized_weight(x.dtype)
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)


def quantize_linear(linear, dtype=torch.float32):
    q = QuantizedLinear(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        dtype=dtype,
    ).to(linear.weight.device)

    with torch.no_grad():
        w = linear.weight.detach().to(dtype)
        row_max = w.abs().amax(dim=1, keepdim=True)
        scale = (row_max / 127.0).clamp_min(1e-12)
        q_int = torch.round(w / scale).clamp(-127, 127).to(torch.int8)

        q.weight_int8.copy_(q_int)
        q.scale.copy_(scale)
        if linear.bias is not None:
            q.bias.copy_(linear.bias.detach().to(dtype))

    return q


def dequantize_linear(qlinear, dtype=torch.float32):
    linear = nn.Linear(
        qlinear.in_features,
        qlinear.out_features,
        bias=qlinear.bias is not None,
    ).to(qlinear.weight_int8.device)

    with torch.no_grad():
        linear.weight.copy_(qlinear.dequantized_weight(dtype))
        if qlinear.bias is not None:
            linear.bias.copy_(qlinear.bias.to(dtype))

    return linear


def quantize_module(module, dtype=torch.float32):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, quantize_linear(child, dtype))
        else:
            quantize_module(child, dtype)
    return module


def dequantize_module(module, dtype=torch.float32):
    for name, child in list(module.named_children()):
        if isinstance(child, QuantizedLinear):
            setattr(module, name, dequantize_linear(child, dtype))
        else:
            dequantize_module(child, dtype)
    return module


def quantize_model(model, dtype=torch.float32):
    for block in model.blocks:
        quantize_module(block, dtype)
    return model


def dequantize_model(model, dtype=torch.float32):
    for block in model.blocks:
        dequantize_module(block, dtype)
    return model


def block_parameter_bytes(model):
    total = 0
    for p in model.blocks.parameters():
        total += p.numel() * p.element_size()
    for b in model.blocks.buffers():
        total += b.numel() * b.element_size()
    return total


def quantization_error(model, reference_state):
    state = model.state_dict()

    stats = {
        "tensors_checked": 0,
        "max_abs_error": 0.0,
        "max_rel_error": 0.0,
        "max_frobenius_rel": 0.0,
    }

    for key, value in state.items():
        if not key.endswith("weight_int8"):
            continue

        prefix = key[: -len("weight_int8")]
        ref = reference_state.get(prefix + "weight")
        if ref is None or ref.shape != value.shape:
            continue

        scale = state[prefix + "scale"]
        dequantized = value.float() * scale.float()

        diff = (ref.float() - dequantized).abs()
        denom = ref.float().abs().clamp_min(1e-8)
        fro_rel = diff.pow(2).sum().sqrt() / ref.float().pow(2).sum().sqrt().clamp_min(1e-8)

        stats["tensors_checked"] += 1
        stats["max_abs_error"] = max(stats["max_abs_error"], diff.max().item())
        stats["max_rel_error"] = max(
            stats["max_rel_error"], (diff / denom).max().item()
        )
        stats["max_frobenius_rel"] = max(stats["max_frobenius_rel"], fro_rel.item())

    return stats


def save_quantized(model, path, extra=None):
    from ..core.checkpoint import model_config_dict

    config = model_config_dict(model, extra)
    config["quantized"] = True
    torch.save({**config, "model_state_dict": model.state_dict()}, path)


def load_quantized_model(path, device):
    checkpoint = torch.load(path, map_location=device)
    if not checkpoint.get("quantized"):
        raise ValueError(f"{path} is not a quantized checkpoint")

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

    quantize_model(loaded_model)

    loaded_model.load_state_dict(checkpoint["model_state_dict"])

    loaded_model.fc_out.weight = loaded_model.token_embedding.weight

    return loaded_model.to(device).eval()
