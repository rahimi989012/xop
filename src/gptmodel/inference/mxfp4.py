import torch
import torch.nn as nn
import torch.nn.functional as F

E2M1_TABLE = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)


def quantize_to_mxfp4(weight, block_size=32):
    orig_shape = weight.shape
    flat = weight.reshape(-1)
    pad_len = (block_size - (flat.size(0) % block_size)) % block_size
    if pad_len > 0:
        flat = F.pad(flat, (0, pad_len), value=0.0)

    num_blocks = flat.size(0) // block_size
    blocks = flat.view(num_blocks, block_size)

    max_vals = blocks.abs().max(dim=1, keepdim=True).values
    scales = torch.clamp(max_vals / 6.0, min=1e-8)
    normed = blocks / scales

    table = E2M1_TABLE.to(weight.device)
    diffs = (normed.unsqueeze(-1) - table.view(1, 1, 16)).abs()
    indices = diffs.argmin(dim=-1).to(torch.uint8)

    ind_flat = indices.view(-1)
    evens = ind_flat[0::2]
    odds = ind_flat[1::2] << 4
    packed = (evens | odds).contiguous()

    return packed, scales.squeeze(1), orig_shape, pad_len


def dequantize_mxfp4(packed, scales, orig_shape, pad_len, block_size=32, target_dtype=torch.bfloat16):
    evens = packed & 0x0F
    odds = (packed >> 4) & 0x0F
    indices = torch.stack([evens, odds], dim=-1).view(-1)

    table = E2M1_TABLE.to(device=packed.device, dtype=target_dtype)
    lut_vals = table[indices.long()]

    num_blocks = scales.size(0)
    blocks = lut_vals.view(num_blocks, block_size)
    scaled = blocks * scales.to(target_dtype).unsqueeze(1)
    flat = scaled.view(-1)

    if pad_len > 0:
        flat = flat[:-pad_len]

    return flat.view(orig_shape)


class MXFP4Linear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, block_size=32):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size

        self.register_buffer("packed_weight", None)
        self.register_buffer("scales", None)
        self.register_buffer("pad_len", torch.tensor(0, dtype=torch.long))
        self.orig_shape = (out_features, in_features)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, linear, block_size=32):
        layer = cls(linear.in_features, linear.out_features, bias=(linear.bias is not None), block_size=block_size)
        packed, scales, shape, pad = quantize_to_mxfp4(linear.weight.data, block_size=block_size)
        layer.packed_weight = packed
        layer.scales = scales
        layer.pad_len = torch.tensor(pad, dtype=torch.long)
        layer.orig_shape = shape
        if linear.bias is not None:
            layer.bias = nn.Parameter(linear.bias.data.clone())
        return layer

    def dequantize_weight(self, dtype=torch.bfloat16):
        return dequantize_mxfp4(
            self.packed_weight,
            self.scales,
            self.orig_shape,
            self.pad_len.item(),
            block_size=self.block_size,
            target_dtype=dtype,
        )

    def forward(self, x):
        w = self.dequantize_weight(dtype=x.dtype)
        return F.linear(x, w, self.bias)

    def memory_bytes(self):
        w_bytes = self.packed_weight.numel() * self.packed_weight.element_size()
        s_bytes = self.scales.numel() * self.scales.element_size()
        b_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        return w_bytes + s_bytes + b_bytes


def quantize_model_mxfp4(model, block_size=32, target_modules=("q_proj", "k_proj", "v_proj", "out_proj", "c_proj")):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and any(t in name for t in target_modules):
            setattr(model, name, MXFP4Linear.from_float(module, block_size=block_size))
        else:
            quantize_model_mxfp4(module, block_size=block_size, target_modules=target_modules)
    return model


class HybridPrecisionPipeline:
    def __init__(self, model):
        self.model = model

    def apply_hybrid(self, block_size=32):
        from gptmodel.bitnet import BitLinear

        for name, module in self.model.named_children():
            if isinstance(module, nn.Linear):
                if any(t in name for t in ("mlp", "ffn", "fc", "w1", "w2", "w3", "gate", "up", "down")):
                    setattr(self.model, name, BitLinear.from_float(module))
                else:
                    setattr(self.model, name, MXFP4Linear.from_float(module, block_size=block_size))
            else:
                hp = HybridPrecisionPipeline(module)
                hp.apply_hybrid(block_size=block_size)
        return self.model
