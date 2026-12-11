import math

import torch


def _quantize_int8_rowwise(t):
    flat = t.float()
    if flat.ndim == 1:
        scale = flat.abs().amax().clamp(min=1e-8) / 127.0
        q = torch.round(flat / scale).clamp(-127.0, 127.0).to(torch.int8)
        return q, scale.unsqueeze(0)
    scale = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.round(flat / scale).clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize_int8_rowwise(q, scale):
    return q.float() * scale.float()


def _newton_schulz_5(g, steps=5, eps=1e-7):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.is_cuda else g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.t()
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.t()
    return x.to(g.dtype)


class AdamMini(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1.5e-5,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        quantize_momentum=True,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "quantize_momentum": quantize_momentum,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            quant_m = group["quantize_momentum"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                use_q = quant_m and p.numel() >= 4096

                if len(state) == 0:
                    state["step"] = 0
                    if use_q:
                        q0, s0 = _quantize_int8_rowwise(torch.zeros_like(grad))
                        state["exp_avg_q"] = q0
                        state["exp_avg_scale"] = s0
                    else:
                        state["exp_avg"] = torch.zeros_like(grad)
                    if p.ndim >= 2:
                        state["vmean"] = torch.zeros(
                            (p.size(0), 1), device=p.device, dtype=torch.float32
                        )
                    else:
                        state["vmean"] = torch.zeros(
                            (1,), device=p.device, dtype=torch.float32
                        )

                state["step"] += 1
                step = state["step"]

                if use_q:
                    exp_avg = _dequantize_int8_rowwise(state["exp_avg_q"], state["exp_avg_scale"])
                else:
                    exp_avg = state["exp_avg"]

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                if p.ndim >= 2:
                    g_sq_mean = grad.pow(2).mean(dim=tuple(range(1, grad.ndim)), keepdim=True)
                    g_sq_mean = g_sq_mean.view(p.size(0), 1)
                else:
                    g_sq_mean = grad.pow(2).mean().view(1)

                vmean = state["vmean"]
                vmean.mul_(beta2).add_(g_sq_mean, alpha=1.0 - beta2)

                bias1 = 1.0 - beta1 ** step
                bias2 = 1.0 - beta2 ** step
                step_size = lr / bias1
                denom = (vmean / bias2).sqrt().add_(eps)
                if p.ndim > 2:
                    denom = denom.view(p.size(0), *([1] * (p.ndim - 1)))

                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)

                if use_q:
                    q_new, s_new = _quantize_int8_rowwise(exp_avg)
                    state["exp_avg_q"] = q_new
                    state["exp_avg_scale"] = s_new

        return loss


class ApolloMini(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1.5e-5,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        rank=1,
        update_proj_gap=200,
        scale=1.0,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "rank": max(int(rank), 1),
            "update_proj_gap": max(int(update_proj_gap), 1),
            "scale": float(scale),
        }
        super().__init__(params, defaults)

    def _make_projector(self, rows, rank, device, seed):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) & 0x7FFFFFFF)
        proj = torch.randn((rows, rank), generator=gen, device=device, dtype=torch.float32)
        proj = proj / (math.sqrt(rows) + 1e-8)
        return proj

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        p_idx = 0
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            rank = group["rank"]
            gap = group["update_proj_gap"]
            scale = group["scale"]

            for p in group["params"]:
                p_idx += 1
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                use_apollo = p.ndim == 2 and min(p.shape) >= 16 and p.numel() >= 4096

                if not use_apollo:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(grad)
                        state["exp_avg_sq"] = torch.zeros_like(grad)
                    state["step"] += 1
                    step = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bias1 = 1.0 - beta1 ** step
                    bias2 = 1.0 - beta2 ** step
                    denom = (exp_avg_sq / bias2).sqrt().add_(eps)
                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_((exp_avg / denom).to(p.dtype), alpha=-(lr / bias1))
                    continue

                rows, cols = p.shape
                proj_left = rows <= cols
                small_dim = rows if proj_left else cols
                large_dim = cols if proj_left else rows
                eff_rank = min(rank, small_dim)

                if len(state) == 0:
                    state["step"] = 0
                    state["seed"] = 10007 * p_idx + 17
                    state["exp_avg"] = torch.zeros((eff_rank, large_dim), device=p.device, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros((eff_rank, large_dim), device=p.device, dtype=torch.float32)

                step = state["step"]
                if step % gap == 0:
                    state["seed"] = (state["seed"] + 7919) & 0x7FFFFFFF
                proj = self._make_projector(small_dim, eff_rank, p.device, state["seed"])

                state["step"] += 1
                step = state["step"]

                low_grad = (proj.t() @ grad) if proj_left else (grad @ proj).t()

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(low_grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(low_grad, low_grad, value=1.0 - beta2)

                bias1 = 1.0 - beta1 ** step
                bias2 = 1.0 - beta2 ** step
                low_update = (exp_avg / bias1) / ((exp_avg_sq / bias2).sqrt().add_(eps))

                raw_norm = low_grad.norm()
                upd_norm = low_update.norm()
                ratio = (upd_norm / (raw_norm + eps)).clamp(max=10.0) * scale

                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(grad.to(p.dtype), alpha=-(lr * float(ratio.item())))

        return loss


class MuonHybrid(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1.5e-5,
        muon_lr_mult=8.0,
        momentum=0.95,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        ns_steps=5,
        quantize_momentum=True,
    ):
        defaults = {
            "lr": lr,
            "muon_lr_mult": float(muon_lr_mult),
            "momentum": float(momentum),
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "ns_steps": int(ns_steps),
            "quantize_momentum": quantize_momentum,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            muon_lr = lr * group["muon_lr_mult"]
            mom = group["momentum"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            quant_m = group["quantize_momentum"]
            is_muon_group = bool(group.get("use_muon", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                use_muon = is_muon_group and p.ndim == 2 and min(p.shape) >= 16

                if use_muon:
                    use_q = quant_m and p.numel() >= 4096
                    if len(state) == 0:
                        state["step"] = 0
                        if use_q:
                            q0, s0 = _quantize_int8_rowwise(torch.zeros_like(grad))
                            state["buf_q"] = q0
                            state["buf_scale"] = s0
                        else:
                            state["buf"] = torch.zeros_like(grad)
                    state["step"] += 1
                    buf = _dequantize_int8_rowwise(state["buf_q"], state["buf_scale"]) if use_q else state["buf"]
                    buf.mul_(mom).add_(grad)
                    ortho = _newton_schulz_5(buf, steps=ns_steps)
                    rms_scale = math.sqrt(max(1.0, p.size(0) / max(p.size(1), 1)))
                    if wd != 0.0:
                        p.data.mul_(1.0 - muon_lr * wd)
                    p.data.add_(ortho.to(p.dtype), alpha=-(muon_lr * rms_scale))
                    if use_q:
                        q_new, s_new = _quantize_int8_rowwise(buf)
                        state["buf_q"] = q_new
                        state["buf_scale"] = s_new
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(grad)
                        state["vmean"] = (
                            torch.zeros((p.size(0), 1), device=p.device, dtype=torch.float32)
                            if p.ndim >= 2
                            else torch.zeros((1,), device=p.device, dtype=torch.float32)
                        )
                    state["step"] += 1
                    step = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    g_sq = (
                        grad.pow(2).mean(dim=tuple(range(1, grad.ndim)), keepdim=True).view(p.size(0), 1)
                        if p.ndim >= 2
                        else grad.pow(2).mean().view(1)
                    )
                    vmean = state["vmean"]
                    vmean.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
                    bias1 = 1.0 - beta1 ** step
                    bias2 = 1.0 - beta2 ** step
                    denom = (vmean / bias2).sqrt().add_(eps)
                    if wd != 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_((exp_avg / denom).to(p.dtype), alpha=-(lr / bias1))

        return loss
