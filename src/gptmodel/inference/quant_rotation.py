import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def fwht(x):
    orig_dim = x.size(-1)
    n = 1 << (orig_dim - 1).bit_length()
    if n != orig_dim:
        x_p = F.pad(x, (0, n - orig_dim), value=0.0)
    else:
        x_p = x
    h = x_p
    step = 1
    while step < n:
        h = h.view(*x_p.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    out = h.view(*x_p.shape) * (1.0 / math.sqrt(n))
    return out[..., :orig_dim]


def quantize_4bit_sym(t):
    qmax = 7.0
    scale = torch.clamp(t.abs().amax(dim=-1, keepdim=True) / qmax, min=1e-6)
    q = torch.clamp(torch.round(t / scale), -8.0, 7.0)
    return q * scale


class QuaRotLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=False, bits=4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.qmax = float((1 << (bits - 1)) - 1)
        self.qmin = -float(1 << (bits - 1))

        self.register_buffer("q_weight", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("w_scale", torch.ones((out_features, 1), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, linear, bits=4):
        layer = cls(linear.in_features, linear.out_features, bias=(linear.bias is not None), bits=bits)
        w_rot = fwht(linear.weight.data.float())
        w_scale = torch.clamp(w_rot.abs().amax(dim=-1, keepdim=True) / layer.qmax, min=1e-6)
        w_q = torch.clamp(torch.round(w_rot / w_scale), layer.qmin, layer.qmax).to(torch.int8)
        layer.q_weight.copy_(w_q)
        layer.w_scale.copy_(w_scale)
        if linear.bias is not None:
            layer.bias.data.copy_(linear.bias.data)
        return layer.to(linear.weight.device)

    def forward(self, x):
        x_rot = fwht(x.float())
        x_q = quantize_4bit_sym(x_rot) if self.bits == 4 else x_rot
        w_deq = self.q_weight.float() * self.w_scale
        out = F.linear(x_q.to(x.dtype), w_deq.to(x.dtype), self.bias)
        return out


class SpinQuantCalibrator:
    def __init__(self, dim, seed=42):
        self.dim = dim
        g = torch.Generator().manual_seed(seed)
        mat = torch.randn((dim, dim), generator=g)
        q_mat, _ = torch.linalg.qr(mat)
        self.rotation = q_mat

    def apply_rotation(self, x):
        return torch.matmul(x.float(), self.rotation.to(x.device)).to(x.dtype)

    def optimize_rotation(self, sample_activations, steps=20, lr=0.05):
        R = nn.Parameter(self.rotation.clone().to(sample_activations.device))
        opt = torch.optim.Adam([R], lr=lr)
        x_f = sample_activations.detach().float()
        for _ in range(steps):
            q_mat, _ = torch.linalg.qr(R)
            x_rot = torch.matmul(x_f, q_mat)
            x_q = quantize_4bit_sym(x_rot)
            loss = F.mse_loss(x_rot, x_q)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.rotation, _ = torch.linalg.qr(R.detach().cpu())
        return self.rotation


def quantize_model_quarot(model, bits=4, target_names=("queries", "keys", "values", "fc_out", "w1", "w2", "w3")):
    replaced = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_names:
                setattr(module, child_name, QuaRotLinear.from_float(child, bits=bits))
                replaced += 1
    return replaced
