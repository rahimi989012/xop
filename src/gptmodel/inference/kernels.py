import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import liger_kernel.transformers as _liger_ext
except ImportError:
    _liger_ext = None

try:
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction as _liger_rms_fn
except Exception:
    _liger_rms_fn = None

try:
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction as _liger_silu_mul_fn
except Exception:
    _liger_silu_mul_fn = None

try:
    from cut_cross_entropy import linear_cross_entropy as _cce_linear_ce
except ImportError:
    _cce_linear_ce = None


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, bias, ignore_index, chunk_size, z_loss_weight, dft_weight):
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_t = targets.reshape(-1)
        total_valid = (flat_t != ignore_index).sum()
        ctx.save_for_backward(flat_h, weight, flat_t, bias, total_valid)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.orig_shape = hidden.shape
        ctx.z_loss_weight = float(z_loss_weight)
        ctx.dft_weight = float(dft_weight)

        if total_valid == 0:
            return hidden.sum() * 0.0

        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        N = flat_h.size(0)
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                h_c = flat_h[start:end].to(weight.dtype)
                t_c = flat_t[start:end]
                logits_c = F.linear(h_c, weight, bias).float()
                if ctx.z_loss_weight == 0.0 and ctx.dft_weight == 0.0:
                    loss_sum = loss_sum + F.cross_entropy(
                        logits_c, t_c, ignore_index=ignore_index, reduction="sum"
                    )
                else:
                    valid = t_c != ignore_index
                    if not valid.any():
                        continue
                    lse = torch.logsumexp(logits_c, dim=-1)
                    safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
                    tgt_logit = logits_c.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                    ce = lse - tgt_logit
                    if ctx.dft_weight > 0.0:
                        prob_t = torch.exp(-ce).clamp(0.0, 1.0)
                        tok_w = (1.0 - ctx.dft_weight) + ctx.dft_weight * prob_t
                        ce = ce * tok_w
                    total_c = ce
                    if ctx.z_loss_weight > 0.0:
                        total_c = total_c + ctx.z_loss_weight * (lse * lse)
                    loss_sum = loss_sum + torch.where(valid, total_c, torch.zeros_like(total_c)).sum()
        return loss_sum / total_valid.float()

    @staticmethod
    def backward(ctx, grad_output):
        flat_h, weight, flat_t, bias, total_valid = ctx.saved_tensors
        ignore_index = ctx.ignore_index
        chunk_size = ctx.chunk_size
        z_w = ctx.z_loss_weight
        dft_w = ctx.dft_weight

        grad_h = torch.zeros_like(flat_h) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        grad_b = torch.zeros_like(bias) if (bias is not None and ctx.needs_input_grad[3]) else None

        if total_valid == 0:
            if grad_h is not None:
                grad_h = grad_h.view(ctx.orig_shape)
            return grad_h, grad_w, None, grad_b, None, None, None, None

        scale = grad_output.float() / total_valid.float()
        N = flat_h.size(0)
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                h_c = flat_h[start:end].to(weight.dtype)
                t_c = flat_t[start:end]
                logits_c = F.linear(h_c, weight, bias).float()
                valid = t_c != ignore_index
                if not valid.any():
                    continue
                probs_c = F.softmax(logits_c, dim=-1)
                row_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)

                if dft_w == 0.0 and z_w == 0.0:
                    probs_c[row_idx, t_c[row_idx]] -= 1.0
                    probs_c = probs_c * valid.unsqueeze(-1).float() * scale
                else:
                    lse = torch.logsumexp(logits_c, dim=-1)
                    if dft_w > 0.0:
                        safe_t = torch.where(valid, t_c, torch.zeros_like(t_c))
                        prob_t = probs_c.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                        tok_w = (1.0 - dft_w) + dft_w * prob_t
                    else:
                        tok_w = torch.ones_like(lse)
                    prob_mult = tok_w + (2.0 * z_w) * lse
                    probs_c = probs_c * prob_mult.unsqueeze(-1)
                    probs_c[row_idx, t_c[row_idx]] -= tok_w[row_idx]
                    probs_c = probs_c * valid.unsqueeze(-1).float() * scale

                d_logits = probs_c.to(weight.dtype)

                if grad_h is not None:
                    grad_h[start:end] = torch.matmul(d_logits, weight).to(grad_h.dtype)
                if grad_w is not None:
                    grad_w.addmm_(d_logits.t(), h_c)
                if grad_b is not None:
                    grad_b.add_(d_logits.sum(dim=0).to(grad_b.dtype))

        if grad_h is not None:
            grad_h = grad_h.view(ctx.orig_shape)
        return grad_h, grad_w, None, grad_b, None, None, None, None


def chunked_linear_cross_entropy(
    hidden_states,
    weight,
    targets,
    bias=None,
    ignore_index=-100,
    chunk_size=128,
    z_loss_weight=0.0,
    dft_weight=0.0,
):
    return _ChunkedLinearCrossEntropyFn.apply(
        hidden_states,
        weight,
        targets,
        bias,
        ignore_index,
        chunk_size,
        float(z_loss_weight),
        float(dft_weight),
    )


def fused_linear_cross_entropy(
    hidden_states,
    weight,
    targets,
    bias=None,
    ignore_index=-100,
    chunk_size=128,
    z_loss_weight=0.0,
    dft_weight=0.0,
):
    if hidden_states.is_cuda and dft_weight == 0.0:
        if _liger_ext is not None and hasattr(_liger_ext, "LigerFusedLinearCrossEntropyLoss"):
            try:
                loss_fn = _liger_ext.LigerFusedLinearCrossEntropyLoss(
                    ignore_index=ignore_index,
                    lse_square_scale=float(z_loss_weight),
                )
            except TypeError:
                loss_fn = _liger_ext.LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index)
            flat_h = hidden_states.reshape(-1, hidden_states.size(-1)).to(weight.dtype)
            flat_t = targets.reshape(-1)
            if (flat_t != ignore_index).any():
                return loss_fn(weight, flat_h, flat_t, bias=bias)
            return hidden_states.sum() * 0.0
        if _cce_linear_ce is not None and bias is None and z_loss_weight == 0.0:
            return _cce_linear_ce(hidden_states.to(weight.dtype), weight, targets, ignore_index=ignore_index)
    return chunked_linear_cross_entropy(
        hidden_states,
        weight,
        targets,
        bias=bias,
        ignore_index=ignore_index,
        chunk_size=chunk_size,
        z_loss_weight=z_loss_weight,
        dft_weight=dft_weight,
    )


def liger_silu_mul(a, b):
    if _liger_silu_mul_fn is not None and a.is_cuda:
        return _liger_silu_mul_fn.apply(a, b)
    return F.silu(a) * b


class LigerRMSNormModule(nn.Module):
    def __init__(self, norm_module):
        super().__init__()
        self.normalized_shape = norm_module.normalized_shape
        self.eps = float(norm_module.eps) if norm_module.eps is not None else 1e-6
        self.weight = norm_module.weight

    def forward(self, x):
        if x.is_cuda and _liger_rms_fn is not None and self.weight is not None:
            return _liger_rms_fn.apply(x, self.weight, self.eps, 0.0, "llama", False)
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)


def apply_liger_kernels(model, patch_blocks=True):
    patched = []
    swiglu_count = 0
    rmsnorm_count = 0

    if patch_blocks:
        for mod in model.modules():
            if _liger_silu_mul_fn is not None and hasattr(mod, "_use_liger"):
                mod._use_liger = True
                swiglu_count += 1

        if _liger_rms_fn is not None:
            for parent in list(model.modules()):
                for child_name, child in list(parent._modules.items()):
                    if isinstance(child, nn.RMSNorm) and child.weight is not None:
                        parent._modules[child_name] = LigerRMSNormModule(child)
                        rmsnorm_count += 1

    if swiglu_count > 0:
        patched.append(f"swiglu:{swiglu_count}")
    if rmsnorm_count > 0:
        patched.append(f"rmsnorm:{rmsnorm_count}")
    if _liger_ext is not None and hasattr(_liger_ext, "LigerFusedLinearCrossEntropyLoss"):
        patched.append("flce")
    elif _cce_linear_ce is not None:
        patched.append("cce")

    return {
        "available": bool(patched),
        "patched": patched,
        "flce": bool(_liger_ext is not None and hasattr(_liger_ext, "LigerFusedLinearCrossEntropyLoss")),
        "cce": bool(_cce_linear_ce is not None),
    }


class LigerFusedCrossEntropy(nn.Module):
    def __init__(self, ignore_index=-100, chunk_size=128, z_loss_weight=0.0, dft_weight=0.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size
        self.z_loss_weight = float(z_loss_weight)
        self.dft_weight = float(dft_weight)

    def forward(self, hidden_states, weight, targets, bias=None):
        return fused_linear_cross_entropy(
            hidden_states,
            weight,
            targets,
            bias=bias,
            ignore_index=self.ignore_index,
            chunk_size=self.chunk_size,
            z_loss_weight=self.z_loss_weight,
            dft_weight=self.dft_weight,
        )


def fused_rms_norm(x, weight, eps=1e-6):
    if x.is_cuda and _liger_rms_fn is not None:
        return _liger_rms_fn.apply(x, weight, eps, 0.0, "llama", False)
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, weight.shape, weight, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def fused_swiglu(x, w1, w2, w3):
    if x.is_cuda and _liger_silu_mul_fn is not None:
        return F.linear(_liger_silu_mul_fn.apply(F.linear(x, w1), F.linear(x, w2)), w3)
    return F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w2), w3)
