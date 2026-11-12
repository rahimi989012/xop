import torch
import torch.nn as nn
import torch.nn.functional as F


class MedusaHead(nn.Module):
    def __init__(self, embed_size, vocab_size):
        super().__init__()
        self.linear1 = nn.Linear(embed_size, embed_size, bias=False)
        self.norm = nn.RMSNorm(embed_size)
        self.linear2 = nn.Linear(embed_size, vocab_size, bias=False)

    def forward(self, x):
        h = F.silu(self.linear1(x))
        h = self.norm(h + x)
        return self.linear2(h)


class MedusaModel(nn.Module):
    def __init__(self, base_model, num_heads=3):
        super().__init__()
        self.base_model = base_model
        self.num_heads = num_heads
        embed_size = base_model.embed_size
        vocab_size = base_model.token_embedding.num_embeddings
        self.medusa_heads = nn.ModuleList([
            MedusaHead(embed_size, vocab_size) for _ in range(num_heads)
        ])
        device = next(base_model.parameters()).device
        self.to(device)

    def forward(self, input_ids, past_keys=None, past_values=None, position_ids=None):
        seq_len = input_ids.size(1)
        x = self.base_model.token_embedding(input_ids)
        mask = self.base_model.make_causal_mask(input_ids) if past_keys is None else None

        new_keys = []
        new_values = []
        for i, block in enumerate(self.base_model.blocks):
            pk = None if past_keys is None else past_keys[i]
            pv = None if past_values is None else past_values[i]
            x, k, v = block(x, mask, pk, pv, position_ids)
            new_keys.append(k)
            new_values.append(v)

        hidden = self.base_model.norm(x)
        base_logits = self.base_model.fc_out(hidden)
        medusa_logits = [head(hidden) for head in self.medusa_heads]
        return base_logits, medusa_logits, new_keys, new_values


def medusa_generate(
    medusa_model,
    tok,
    prompt_ids,
    max_new_tokens=100,
    temperature=0.0,
    device="cpu",
):
    medusa_model.eval()
    if isinstance(prompt_ids, list):
        current_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    else:
        current_ids = prompt_ids.to(device)

    generated = []
    past_keys = None
    past_values = None

    base_logits, medusa_logits, past_keys, past_values = medusa_model(current_ids)
    last_base_logit = base_logits[:, -1, :]

    if temperature == 0.0:
        next_token = torch.argmax(last_base_logit, dim=-1).item()
    else:
        probs = F.softmax(last_base_logit / temperature, dim=-1)
        next_token = torch.multinomial(probs, 1).item()

    generated.append(next_token)

    while len(generated) < max_new_tokens:
        if next_token == tok.eos_id:
            break

        candidates = [next_token]
        for head_idx in range(medusa_model.num_heads):
            m_logit = medusa_logits[head_idx][:, -1, :]
            c_token = torch.argmax(m_logit, dim=-1).item()
            candidates.append(c_token)

        cand_tensor = torch.tensor([candidates], dtype=torch.long, device=device)
        verify_base, verify_medusa, new_pk, new_pv = medusa_model(
            cand_tensor, past_keys=past_keys, past_values=past_values
        )

        accepted = [candidates[0]]
        for i in range(len(candidates) - 1):
            pred_from_cand = torch.argmax(verify_base[:, i, :], dim=-1).item()
            if pred_from_cand == candidates[i + 1]:
                accepted.append(candidates[i + 1])
                if candidates[i + 1] == tok.eos_id:
                    break
            else:
                accepted.append(pred_from_cand)
                break

        for t in accepted[1:]:
            generated.append(t)
            if len(generated) >= max_new_tokens or t == tok.eos_id:
                break

        next_token = accepted[-1]
        past_keys = new_pk
        past_values = new_pv
        medusa_logits = verify_medusa

    return generated

