import torch
import torch.nn.functional as F


class MaskedDiffusionScheduler:
    def __init__(self, mask_token_id, total_steps=10):
        self.mask_token_id = mask_token_id
        self.total_steps = total_steps

    def q_sample(self, x_0, step):
        p_mask = float(step) / float(max(1, self.total_steps))
        rand_mask = torch.rand_like(x_0, dtype=torch.float32) < p_mask
        x_t = torch.where(rand_mask, torch.tensor(self.mask_token_id, device=x_0.device), x_0)
        return x_t, rand_mask

    @torch.no_grad()
    def p_sample_step(self, model, x_t, step, fixed_mask=None, temperature=0.7):
        device = x_t.device
        model.eval()

        res = model(x_t, is_causal=False)
        logits = res[0] if isinstance(res, tuple) else res

        if temperature > 0:
            probs = F.softmax(logits / temperature, dim=-1)
            pred_tokens = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view_as(x_t)
        else:
            pred_tokens = logits.argmax(dim=-1)

        is_currently_masked = (x_t == self.mask_token_id)
        if fixed_mask is not None:
            is_currently_masked = is_currently_masked & (~fixed_mask)

        updated_tokens = torch.where(is_currently_masked, pred_tokens, x_t)

        if step > 1:
            next_p_mask = float(step - 1) / float(self.total_steps)
            re_mask_prob = torch.rand_like(x_t, dtype=torch.float32) < next_p_mask
            re_mask = re_mask_prob & is_currently_masked
            updated_tokens = torch.where(re_mask, torch.tensor(self.mask_token_id, device=device), updated_tokens)

        return updated_tokens

    @torch.no_grad()
    def generate_infill(self, model, prefix_tokens, suffix_tokens, infill_len=16, steps=None, temperature=0.7):
        device = next(model.parameters()).device
        steps = steps or self.total_steps

        prefix = list(prefix_tokens)
        suffix = list(suffix_tokens)

        full_seq = prefix + [self.mask_token_id] * infill_len + suffix
        x_t = torch.tensor([full_seq], dtype=torch.long, device=device)

        fixed = [True] * len(prefix) + [False] * infill_len + [True] * len(suffix)
        fixed_mask = torch.tensor([fixed], dtype=torch.bool, device=device)

        for s in range(steps, 0, -1):
            x_t = self.p_sample_step(model, x_t, s, fixed_mask=fixed_mask, temperature=temperature)

        return x_t[0].tolist()
