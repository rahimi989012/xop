import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import liger_kernel.transformers as _liger_ext
except ImportError:
    _liger_ext = None


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, bias, ignore_index, chunk_size):
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_t = targets.reshape(-1)
        total_valid = (flat_t != ignore_index).sum()
        ctx.save_for_backward(flat_h, weight, flat_t, bias, total_valid)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.orig_shape = hidden.shape

        if total_valid == 0:
            return hidden.sum() * 0.0

        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        N = flat_h.size(0)
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                h_c = flat_h[start:end].to(weight.dtype)
                logits_c = F.linear(h_c, weight, bias).float()
                loss_sum = loss_sum + F.cross_entropy(
                    logits_c, flat_t[start:end], ignore_index=ignore_index, reduction="sum"
                )
        return loss_sum / total_valid.float()

    @staticmethod
    def backward(ctx, grad_output):
        flat_h, weight, flat_t, bias, total_valid = ctx.saved_tensors
        ignore_index = ctx.ignore_index
        chunk_size = ctx.chunk_size

        grad_h = torch.zeros_like(flat_h) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
        grad_b = torch.zeros_like(bias) if (bias is not None and ctx.needs_input_grad[3]) else None

        if total_valid == 0:
            if grad_h is not None:
                grad_h = grad_h.view(ctx.orig_shape)
            return grad_h, grad_w, None, grad_b, None, None

        scale = grad_output.float() / total_valid.float()
        N = flat_h.size(0)
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                h_c = flat_h[start:end].to(weight.dtype)
                t_c = flat_t[start:end]
                logits_c = F.linear(h_c, weight, bias).float()
                probs_c = F.softmax(logits_c, dim=-1)
                valid = t_c != ignore_index
                if valid.any():
                    row_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    probs_c[row_idx, t_c[row_idx]] -= 1.0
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
        return grad_h, grad_w, None, grad_b, None, None


def chunked_linear_cross_entropy(hidden_states, weight, targets, bias=None, ignore_index=-100, chunk_size=128):
    return _ChunkedLinearCrossEntropyFn.apply(
        hidden_states, weight, targets, bias, ignore_index, chunk_size
    )


class LigerFusedCrossEntropy(nn.Module):
    def __init__(self, ignore_index=-100, chunk_size=128):
        super().__init__()
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size

    def forward(self, hidden_states, weight, targets, bias=None):
        if _liger_ext is not None and hidden_states.is_cuda and hasattr(_liger_ext, "LigerFusedLinearCrossEntropyLoss"):
            loss_fn = _liger_ext.LigerFusedLinearCrossEntropyLoss(ignore_index=self.ignore_index)
            return loss_fn(weight, hidden_states.reshape(-1, hidden_states.size(-1)), targets.reshape(-1), bias=bias)
        return chunked_linear_cross_entropy(
            hidden_states, weight, targets, bias=bias,
            ignore_index=self.ignore_index, chunk_size=self.chunk_size
        )


def fused_rms_norm(x, weight, eps=1e-6):
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, weight.shape, weight, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def fused_swiglu(x, w1, w2, w3):
    return F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w2), w3)
