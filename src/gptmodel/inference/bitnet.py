import torch
import torch.nn as nn
import torch.nn.functional as F


def weight_quant(w):
    scale = w.abs().mean().clamp(min=1e-5)
    w_scaled = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return w + (w_scaled * scale - w).detach()


def activation_quant(x):
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    x_scaled = torch.clamp(torch.round(x * scale), -128.0, 127.0)
    return x + (x_scaled / scale - x).detach()


class BitLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.rms_norm = nn.RMSNorm(in_features)

    @classmethod
    def from_float(cls, linear):
        layer = cls(linear.in_features, linear.out_features, bias=(linear.bias is not None))
        layer.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            layer.bias.data.copy_(linear.bias.data)
        return layer

    def forward(self, x):
        normed = self.rms_norm(x)
        w_q = weight_quant(self.weight)
        x_q = activation_quant(normed)
        return F.linear(x_q, w_q, self.bias)


def quantize_model_bitnet(model):
    for name, module in list(model.named_children()):
        if isinstance(module, nn.Linear) and name != "fc_out":
            new_linear = BitLinear.from_float(module)
            setattr(model, name, new_linear)
        else:
            quantize_model_bitnet(module)
    return model
