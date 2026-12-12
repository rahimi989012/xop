import ast
import json
import re

import torch
import torch.nn.functional as F

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL | re.IGNORECASE)


def rule_based_syntax_reward(completion_text):
    try:
        ast.parse(completion_text)
        return 1.0
    except SyntaxError:
        pass

    try:
        lines = completion_text.strip().splitlines()
        for i, l in enumerate(lines):
            if l.startswith("```"):
                end = len(lines)
                for j in range(i + 1, len(lines)):
                    if lines[j].startswith("```"):
                        end = j
                        break
                code = "\n".join(lines[i + 1:end])
                ast.parse(code)
                return 1.0
    except Exception:
        pass
    return 0.0


def rule_based_tool_call_reward(completion_text, allowed_tools=None):
    matches = _TOOL_CALL_RE.findall(completion_text or "")
    if not matches:
        return 0.0
    allowed = set(allowed_tools) if allowed_tools else None
    valid = 0
    for raw in matches:
        try:
            obj = json.loads(raw)
        except Exception:
            return 0.0
        if not isinstance(obj, dict):
            return 0.0
        name = obj.get("name")
        args = obj.get("arguments")
        if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
            return 0.0
        if allowed is not None and name not in allowed:
            return 0.0
        valid += 1
    return 1.0 if valid > 0 else 0.0


def rule_based_json_reward(completion_text):
    if rule_based_tool_call_reward(completion_text) > 0.0:
        return 1.0

    clean = completion_text.strip()
    if clean.startswith("```json") and clean.endswith("```"):
        clean = clean[7:-3].strip()
    elif clean.startswith("```") and clean.endswith("```"):
        clean = clean[3:-3].strip()

    try:
        data = json.loads(clean)
        if isinstance(data, dict):
            if "type" in data:
                return 1.0
            if "tool" in data and "arguments" in data:
                return 1.0
            if "name" in data and "arguments" in data:
                return 1.0
    except Exception:
        pass
    return 0.0


class ProcessRewardModel(torch.nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.norm = torch.nn.RMSNorm(embed_size)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(embed_size, max(32, embed_size // 2)),
            torch.nn.GELU(),
            torch.nn.Linear(max(32, embed_size // 2), 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.norm(x))


def rule_based_prm_step_reward(step_text, context=""):
    s = step_text.strip()
    if not s or len(s) < 5:
        return 0.0

    score = 0.5
    keywords = ["inspect", "check", "verify", "test", "fix", "because", "logic", "error", "return", "import"]
    lower = s.lower()
    for kw in keywords:
        if kw in lower:
            score += 0.05

    if "```" in s:
        try:
            lines = s.splitlines()
            for i, l in enumerate(lines):
                if l.startswith("```"):
                    end = len(lines)
                    for j in range(i + 1, len(lines)):
                        if lines[j].startswith("```"):
                            end = j
                            break
                    code = "\n".join(lines[i + 1:end])
                    ast.parse(code)
                    score += 0.2
                    break
        except Exception:
            score -= 0.2

    return min(1.0, max(0.0, score))


def prm_think_reward(think_content):
    if not think_content or not think_content.strip():
        return 0.0
    steps = [p.strip() for p in think_content.split("\n\n") if p.strip()]
    if not steps:
        return 0.0
    scores = [rule_based_prm_step_reward(st) for st in steps]
    return sum(scores) / len(scores)


def has_reward_variance(rewards, eps=1e-6):
    if len(rewards) < 2:
        return False
    r = torch.tensor(rewards, dtype=torch.float32)
    return bool((r.max() - r.min()).item() > eps)


def compute_group_advantages(rewards, eps=1e-6):
    r = torch.tensor(rewards, dtype=torch.float32)
    mean = r.mean()
    std = r.std(unbiased=False)
    if std < eps:
        return torch.zeros_like(r)
    return (r - mean) / (std + eps)


def compute_dr_grpo_advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    return r - r.mean()


def grpo_loss(
    log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    clip_eps=0.2,
    kl_weight=0.01,
):
    ratio = torch.exp(log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    kl = torch.exp(ref_log_probs - log_probs) - (ref_log_probs - log_probs) - 1.0
    kl_loss = kl.mean()

    return policy_loss + kl_weight * kl_loss


def dapo_loss(
    token_log_probs,
    old_token_log_probs,
    advantages,
    mask=None,
    clip_low=0.2,
    clip_high=0.28,
    ref_token_log_probs=None,
    kl_weight=0.0,
):
    log_ratio = (token_log_probs - old_token_log_probs).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1) if (advantages.ndim < ratio.ndim) else advantages
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - float(clip_low), 1.0 + float(clip_high)) * adv
    per_tok = -torch.min(surr1, surr2)

    if kl_weight > 0.0 and ref_token_log_probs is not None:
        delta = (ref_token_log_probs - token_log_probs).clamp(-10.0, 10.0)
        per_tok = per_tok + float(kl_weight) * (torch.exp(delta) - delta - 1.0)

    if mask is not None:
        m = mask.float()
        return (per_tok * m).sum() / m.sum().clamp(min=1.0)
    return per_tok.mean()


def gspo_loss(
    token_log_probs,
    old_token_log_probs,
    advantages,
    mask=None,
    clip_low=0.2,
    clip_high=0.28,
    ref_token_log_probs=None,
    kl_weight=0.0,
):
    if mask is not None:
        m = mask.float()
        denom = m.sum(dim=-1).clamp(min=1.0)
        seq_log_ratio = ((token_log_probs - old_token_log_probs) * m).sum(dim=-1) / denom
    else:
        seq_log_ratio = (token_log_probs - old_token_log_probs).mean(dim=-1)

    seq_ratio = torch.exp(seq_log_ratio.clamp(-10.0, 10.0))
    surr1 = seq_ratio * advantages
    surr2 = torch.clamp(seq_ratio, 1.0 - float(clip_low), 1.0 + float(clip_high)) * advantages
    loss = -torch.min(surr1, surr2).mean()

    if kl_weight > 0.0 and ref_token_log_probs is not None:
        if mask is not None:
            m = mask.float()
            delta = ((ref_token_log_probs - token_log_probs) * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        else:
            delta = (ref_token_log_probs - token_log_probs).mean(dim=-1)
        delta = delta.clamp(-10.0, 10.0)
        loss = loss + float(kl_weight) * (torch.exp(delta) - delta - 1.0).mean()

    return loss


class GRPOTrainer:
    def __init__(
        self,
        model,
        ref_model,
        tokenizer,
        optimizer,
        group_size=4,
        clip_eps=0.2,
        clip_high=0.28,
        kl_weight=0.01,
        algorithm="grpo",
        dynamic_filter=False,
        device="cpu",
    ):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.clip_high = clip_high
        self.kl_weight = kl_weight
        self.algorithm = algorithm
        self.dynamic_filter = bool(dynamic_filter)
        self.device = device

    def _encode_prompt(self, prompt_text):
        from ..inference.generation import build_prompt

        if hasattr(self.tokenizer, "format_messages"):
            msgs = prompt_text if isinstance(prompt_text, list) else [{"role": "user", "content": str(prompt_text)}]
            ids = self.tokenizer.format_messages(msgs, add_generation_prompt=True)
            return torch.tensor([ids], dtype=torch.long, device=self.device)
        return build_prompt(self.tokenizer, str(prompt_text), self.device)

    def sample_group(self, prompt_text, max_new_tokens=64, temperature=0.8):
        from ..inference.generation import generate

        prompt_ids = self._encode_prompt(prompt_text)
        completions = []
        token_lists = []

        self.model.eval()
        for _ in range(self.group_size):
            tokens = generate(
                self.model,
                self.tokenizer,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            text = self.tokenizer.decode(tokens)
            completions.append(text)
            token_lists.append(tokens)

        return completions, token_lists, prompt_ids

    def train_step(self, prompt_text, reward_fn=None):
        completions, token_lists, prompt_ids = self.sample_group(prompt_text)

        if reward_fn is None:
            rewards = [
                0.5 * rule_based_syntax_reward(c) + 0.5 * rule_based_json_reward(c)
                for c in completions
            ]
        else:
            rewards = [float(reward_fn(c)) for c in completions]

        if self.dynamic_filter and not has_reward_variance(rewards):
            return {
                "loss": 0.0,
                "rewards": rewards,
                "mean_reward": sum(rewards) / max(1, len(rewards)),
                "skipped": True,
            }

        if self.algorithm in ("dr_grpo", "dapo"):
            advantages = compute_dr_grpo_advantages(rewards).to(self.device)
        else:
            advantages = compute_group_advantages(rewards).to(self.device)

        self.model.train()
        self.optimizer.zero_grad()
        total_loss = 0.0
        n_used = 0

        for i, tokens in enumerate(token_lists):
            if not tokens:
                continue
            seq = torch.cat([prompt_ids, torch.tensor([tokens], dtype=torch.long, device=self.device)], dim=1)
            logits, _, _ = self.model(seq)
            prompt_len = prompt_ids.size(1)
            gen_logits = logits[:, prompt_len - 1 : -1, :].float()
            gen_targets = seq[:, prompt_len:]

            token_log_probs = -F.cross_entropy(
                gen_logits.reshape(-1, gen_logits.size(-1)),
                gen_targets.reshape(-1),
                reduction="none",
            ).view(1, -1)

            with torch.no_grad():
                if self.ref_model is not None and self.kl_weight > 0.0:
                    ref_logits, _, _ = self.ref_model(seq)
                    ref_gen_logits = ref_logits[:, prompt_len - 1 : -1, :].float()
                    ref_token_log_probs = -F.cross_entropy(
                        ref_gen_logits.reshape(-1, ref_gen_logits.size(-1)),
                        gen_targets.reshape(-1),
                        reduction="none",
                    ).view(1, -1)
                else:
                    ref_token_log_probs = token_log_probs.detach()

            old_token_log_probs = token_log_probs.detach()

            if self.algorithm == "dapo":
                loss = dapo_loss(
                    token_log_probs,
                    old_token_log_probs,
                    advantages[i : i + 1],
                    clip_low=self.clip_eps,
                    clip_high=self.clip_high,
                    ref_token_log_probs=ref_token_log_probs,
                    kl_weight=self.kl_weight,
                )
            elif self.algorithm == "gspo":
                loss = gspo_loss(
                    token_log_probs,
                    old_token_log_probs,
                    advantages[i : i + 1],
                    clip_low=self.clip_eps,
                    clip_high=self.clip_high,
                    ref_token_log_probs=ref_token_log_probs,
                    kl_weight=self.kl_weight,
                )
            elif self.algorithm == "dr_grpo":
                loss = dapo_loss(
                    token_log_probs,
                    old_token_log_probs,
                    advantages[i : i + 1],
                    clip_low=self.clip_eps,
                    clip_high=self.clip_eps,
                    ref_token_log_probs=ref_token_log_probs,
                    kl_weight=self.kl_weight,
                )
            else:
                loss = grpo_loss(
                    token_log_probs.mean(),
                    old_token_log_probs.mean(),
                    ref_token_log_probs.mean(),
                    advantages[i],
                    clip_eps=self.clip_eps,
                    kl_weight=self.kl_weight,
                )

            loss.backward()
            total_loss += float(loss.item())
            n_used += 1

        if n_used > 0:
            self.optimizer.step()
        return {
            "loss": total_loss / max(1, n_used),
            "rewards": rewards,
            "mean_reward": sum(rewards) / max(1, len(rewards)),
            "skipped": False,
        }
