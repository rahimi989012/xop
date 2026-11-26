import torch
import torch.nn as nn
import torch.nn.functional as F

HAS_FP8_E4M3 = hasattr(torch, "float8_e4m3fn")
HAS_FP8_E5M2 = hasattr(torch, "float8_e5m2")
FP8_DTYPE = getattr(torch, "float8_e4m3fn", torch.int8)


class FP8Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.register_buffer("weight_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(1.0, dtype=torch.float32))

        if HAS_FP8_E4M3:
            self.register_buffer(
                "weight",
                torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn, device=device),
            )
        else:
            self.register_buffer(
                "weight",
                torch.zeros((out_features, in_features), dtype=torch.int8, device=device),
            )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=dtype or torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, linear, scale=None):
        out_f, in_f = linear.weight.shape
        has_bias = linear.bias is not None
        layer = cls(in_f, out_f, bias=has_bias, device=linear.weight.device)

        w = linear.weight.detach().float()
        w_max = w.abs().max().clamp(min=1e-6)
        max_val = 448.0 if HAS_FP8_E4M3 else 127.0
        w_scale = w_max / max_val
        w_scaled = (w / w_scale).clamp(min=-max_val, max=max_val)

        if HAS_FP8_E4M3:
            layer.weight = w_scaled.to(torch.float8_e4m3fn)
        else:
            layer.weight = w_scaled.round().to(torch.int8)

        layer.weight_scale.fill_(w_scale.item())
        if has_bias:
            layer.bias.data.copy_(linear.bias.data)
        return layer

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1, x.size(-1))

        if HAS_FP8_E4M3 and x_flat.is_cuda and hasattr(torch, "_scaled_mm"):
            try:
                x_max = x_flat.abs().max().clamp(min=1e-6)
                x_scale = x_max / 448.0
                x_fp8 = (x_flat / x_scale).clamp(min=-448.0, max=448.0).to(torch.float8_e4m3fn)
                out, _ = torch._scaled_mm(
                    x_fp8,
                    self.weight.t(),
                    scale_a=x_scale,
                    scale_b=self.weight_scale,
                    out_dtype=x.dtype,
                )
                if self.bias is not None:
                    out = out + self.bias
                return out.reshape(orig_shape[:-1] + (self.out_features,))
            except Exception:
                pass

        w_float = self.weight.to(torch.float32) * self.weight_scale
        out = F.linear(x_flat.to(torch.float32), w_float, self.bias.float() if self.bias is not None else None)
        return out.to(x.dtype).reshape(orig_shape[:-1] + (self.out_features,))


def quantize_model_fp8(model):
    for block in model.blocks:
        if hasattr(block, "self_attention"):
            sa = block.self_attention
            for name in ["queries", "keys", "values", "fc_out"]:
                if hasattr(sa, name) and isinstance(getattr(sa, name), nn.Linear):
                    setattr(sa, name, FP8Linear.from_float(getattr(sa, name)))
            for name in ["wq_a", "wq_b", "wkv_a", "wkv_b"]:
                if hasattr(sa, name) and isinstance(getattr(sa, name), nn.Linear):
                    setattr(sa, name, FP8Linear.from_float(getattr(sa, name)))

        if hasattr(block, "feed_forward"):
            ff = block.feed_forward
            if hasattr(ff, "w1") and isinstance(ff.w1, nn.Linear):
                ff.w1 = FP8Linear.from_float(ff.w1)
                ff.w2 = FP8Linear.from_float(ff.w2)
                ff.w3 = FP8Linear.from_float(ff.w3)
            elif hasattr(ff, "experts"):
                for expert in ff.experts:
                    expert.w1 = FP8Linear.from_float(expert.w1)
                    expert.w2 = FP8Linear.from_float(expert.w2)
                    expert.w3 = FP8Linear.from_float(expert.w3)
            elif hasattr(ff, "routed_experts"):
                for expert in ff.routed_experts:
                    expert.w1 = FP8Linear.from_float(expert.w1)
                    expert.w2 = FP8Linear.from_float(expert.w2)
                    expert.w3 = FP8Linear.from_float(expert.w3)
    return model


def fp8_quantization_error(model, reference_state):
    max_abs = 0.0
    for name, param in model.named_parameters():
        if name in reference_state:
            ref = reference_state[name]
            diff = (param.detach().float() - ref.detach().float()).abs().max().item()
            if diff > max_abs:
                max_abs = diff
    return {"max_abs_error": max_abs}


def save_fp8_model(model, path):
    torch.save(model.state_dict(), path)


def load_fp8_model(model, path, device="cpu"):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model.to(device)

