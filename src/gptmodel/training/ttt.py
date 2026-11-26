import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransientLoRALinear(nn.Module):
    def __init__(self, base_linear, rank=4, alpha=8.0):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False

        self.rank = rank
        self.scaling = alpha / rank
        in_dim = base_linear.in_features
        out_dim = base_linear.out_features

        self.lora_a = nn.Parameter(torch.randn(rank, in_dim, device=base_linear.weight.device) * (1.0 / math.sqrt(rank)))
        self.lora_b = nn.Parameter(torch.zeros(out_dim, rank, device=base_linear.weight.device))

    @property
    def in_features(self):
        return self.base_linear.in_features

    @property
    def out_features(self):
        return self.base_linear.out_features

    @property
    def weight(self):
        return self.base_linear.weight

    @property
    def bias(self):
        return self.base_linear.bias

    def forward(self, x):
        base_out = self.base_linear(x)
        lora_out = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return base_out + lora_out


class TransientAdapterManager:
    @staticmethod
    def attach(model, rank=4, alpha=8.0, target_names=("queries", "values", "w1", "w2")):
        attached_count = 0
        for name, module in list(model.named_modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, nn.Linear) and not isinstance(child, TransientLoRALinear):
                    if child_name in target_names or any(t in child_name for t in target_names):
                        wrapped = TransientLoRALinear(child, rank=rank, alpha=alpha)
                        setattr(module, child_name, wrapped)
                        attached_count += 1
        return attached_count

    @staticmethod
    def detach(model):
        detached_count = 0
        for name, module in list(model.named_modules()):
            for child_name, child in list(module.named_children()):
                if isinstance(child, TransientLoRALinear):
                    setattr(module, child_name, child.base_linear)
                    for p in child.base_linear.parameters():
                        p.requires_grad = True
                    detached_count += 1
        return detached_count

    @staticmethod
    def reset(model):
        for module in model.modules():
            if isinstance(module, TransientLoRALinear):
                nn.init.zeros_(module.lora_b)

    @staticmethod
    def get_adapter_params(model):
        params = []
        for module in model.modules():
            if isinstance(module, TransientLoRALinear):
                params.extend([module.lora_a, module.lora_b])
        return params

    @staticmethod
    def adapter_memory_bytes(model):
        total = 0
        for module in model.modules():
            if isinstance(module, TransientLoRALinear):
                total += module.lora_a.numel() * module.lora_a.element_size()
                total += module.lora_b.numel() * module.lora_b.element_size()
        return total


class PolicyOfThoughtsTrainer:
    def __init__(self, model, lr=1e-3, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer
        self.lr = lr
        self.optimizer = None
        self._setup_optimizer()

    def _setup_optimizer(self):
        params = TransientAdapterManager.get_adapter_params(self.model)
        if params:
            self.optimizer = torch.optim.AdamW(params, lr=self.lr)
        else:
            self.optimizer = None

    def adapt_step(self, prompt_ids, candidate_ids, reward, clip_grad=1.0):
        if self.optimizer is None:
            self._setup_optimizer()
        if self.optimizer is None:
            return 0.0

        device = next(self.model.parameters()).device
        p_ids = prompt_ids.to(device)
        c_ids = candidate_ids.to(device)

        full_seq = torch.cat([p_ids, c_ids], dim=-1)
        res = self.model(full_seq)
        logits = res[0] if isinstance(res, tuple) else res

        prompt_len = p_ids.size(-1)
        gen_logits = logits[:, prompt_len - 1 : -1, :]
        gen_targets = full_seq[:, prompt_len:]

        log_p = -F.cross_entropy(
            gen_logits.reshape(-1, gen_logits.size(-1)),
            gen_targets.reshape(-1),
            reduction="mean",
        )

        loss = -float(reward) * log_p

        self.optimizer.zero_grad()
        loss.backward()

        if clip_grad > 0:
            params = TransientAdapterManager.get_adapter_params(self.model)
            torch.nn.utils.clip_grad_norm_(params, clip_grad)

        self.optimizer.step()
        return float(loss.item())

    def adapt_from_execution(self, prompt_text, candidate_text, success, steps=3):
        if not self.tokenizer:
            return 0.0

        device = next(self.model.parameters()).device
        p_tokens = self.tokenizer.encode(prompt_text, add_sos_eos=False)
        c_tokens = self.tokenizer.encode(candidate_text, add_sos_eos=False)

        prompt_ids = torch.tensor([[self.tokenizer.sos_id] + p_tokens], dtype=torch.long, device=device)
        candidate_ids = torch.tensor([c_tokens + [self.tokenizer.eos_id]], dtype=torch.long, device=device)

        reward = 1.0 if success else -1.0
        total_loss = 0.0

        for _ in range(steps):
            total_loss += self.adapt_step(prompt_ids, candidate_ids, reward=reward)

        return total_loss / max(1, steps)
