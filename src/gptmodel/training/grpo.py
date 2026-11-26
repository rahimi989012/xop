import ast
import json
import torch
import torch.nn.functional as F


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


def rule_based_json_reward(completion_text):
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


def compute_group_advantages(rewards, eps=1e-6):
    r = torch.tensor(rewards, dtype=torch.float32)
    mean = r.mean()
    std = r.std(unbiased=False)
    if std < eps:
        return torch.zeros_like(r)
    return (r - mean) / (std + eps)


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


class GRPOTrainer:
    def __init__(
        self,
        model,
        ref_model,
        tokenizer,
        optimizer,
        group_size=4,
        clip_eps=0.2,
        kl_weight=0.01,
        device="cpu",
    ):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = optimizer
        self.group_size = group_size
        self.clip_eps = clip_eps
        self.kl_weight = kl_weight
        self.device = device

    def sample_group(self, prompt_text, max_new_tokens=64, temperature=0.8):
        from ..inference.generation import build_prompt, generate

        prompt_ids = build_prompt(self.tokenizer, prompt_text, self.device)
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

        advantages = compute_group_advantages(rewards).to(self.device)

        self.model.train()
        self.optimizer.zero_grad()
        total_loss = 0.0

        for i, tokens in enumerate(token_lists):
            seq = torch.cat([prompt_ids, torch.tensor([tokens], device=self.device)], dim=1)
            logits, _, _ = self.model(seq)
            prompt_len = prompt_ids.size(1)
            gen_logits = logits[:, prompt_len - 1 : -1, :]
            gen_targets = seq[:, prompt_len:]

            log_p = -F.cross_entropy(
                gen_logits.reshape(-1, gen_logits.size(-1)),
                gen_targets.reshape(-1),
                reduction="mean",
            )

            with torch.no_grad():
                if self.ref_model is not None:
                    ref_logits, _, _ = self.ref_model(seq)
                    ref_gen_logits = ref_logits[:, prompt_len - 1 : -1, :]
                    ref_log_p = -F.cross_entropy(
                        ref_gen_logits.reshape(-1, ref_gen_logits.size(-1)),
                        gen_targets.reshape(-1),
                        reduction="mean",
                    )
                else:
                    ref_log_p = log_p.detach()

            old_log_p = log_p.detach()
            loss = grpo_loss(
                log_p,
                old_log_p,
                ref_log_p,
                advantages[i],
                clip_eps=self.clip_eps,
                kl_weight=self.kl_weight,
            )
            loss.backward()
            total_loss += loss.item()

        self.optimizer.step()
        return {
            "loss": total_loss / max(1, len(token_lists)),
            "rewards": rewards,
            "mean_reward": sum(rewards) / max(1, len(rewards)),
        }

