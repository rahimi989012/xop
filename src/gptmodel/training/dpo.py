import copy

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def build_dpo_example(tokenizer, prompt, completion, max_seq_len=None):
    if hasattr(tokenizer, "format_messages"):
        if isinstance(prompt, list):
            msgs = list(prompt)
        else:
            msgs = [{"role": "user", "content": str(prompt).strip()}]
        prompt_ids = tokenizer.format_messages(msgs, add_generation_prompt=True)
        completion_ids = tokenizer.encode(str(completion).strip(), add_sos_eos=False) + [tokenizer.im_end_id]
    else:
        prompt_ids = tokenizer.encode("<user>" + str(prompt).strip() + "</user><assistant>", add_sos_eos=False)
        prompt_ids = [tokenizer.sos_id] + prompt_ids
        completion_ids = tokenizer.encode(str(completion).strip(), add_sos_eos=False) + [tokenizer.eos_id]

    input_ids = prompt_ids + completion_ids
    completion_mask = [0] * len(prompt_ids) + [1] * len(completion_ids)

    if max_seq_len is not None and len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        completion_mask = completion_mask[:max_seq_len]

    return input_ids, completion_mask


class PreferenceDataset(Dataset):
    def __init__(self, examples, tokenizer, max_seq_len=None):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        chosen_ids, chosen_mask = build_dpo_example(
            self.tokenizer, example["prompt"], example["chosen"], max_seq_len=self.max_seq_len
        )
        rejected_ids, rejected_mask = build_dpo_example(
            self.tokenizer, example["prompt"], example["rejected"], max_seq_len=self.max_seq_len
        )

        return (
            torch.tensor(chosen_ids, dtype=torch.long),
            torch.tensor(chosen_mask, dtype=torch.long),
            torch.tensor(rejected_ids, dtype=torch.long),
            torch.tensor(rejected_mask, dtype=torch.long),
        )


def make_dpo_collate_fn(pad_id):
    def collate(batch):
        chosen_ids, chosen_masks, rejected_ids, rejected_masks = zip(*batch, strict=True)

        return (
            pad_sequence(chosen_ids, batch_first=True, padding_value=pad_id),
            pad_sequence(chosen_masks, batch_first=True, padding_value=0),
            pad_sequence(rejected_ids, batch_first=True, padding_value=pad_id),
            pad_sequence(rejected_masks, batch_first=True, padding_value=0),
        )

    return collate


def compute_sequence_logprobs(model, input_ids, completion_mask, normalize_length=False, use_chunked=False, chunk_size=128):
    targets = input_ids[:, 1:]
    mask = completion_mask[:, 1:].float()

    if use_chunked:
        res = model(input_ids, return_hidden_states=True)
        hidden = res[-1][:, :-1, :]
        B, S, D = hidden.shape
        weight = model.fc_out.weight
        bias = model.fc_out.bias
        flat_h = hidden.reshape(-1, D)
        flat_t = targets.reshape(-1)
        flat_logps = []
        for start in range(0, flat_h.size(0), chunk_size):
            end = min(start + chunk_size, flat_h.size(0))
            logits_c = F.linear(flat_h[start:end].to(weight.dtype), weight, bias).float()
            lse = torch.logsumexp(logits_c, dim=-1)
            tgt_logit = logits_c.gather(-1, flat_t[start:end].unsqueeze(-1)).squeeze(-1)
            flat_logps.append(tgt_logit - lse)
        token_logps = torch.cat(flat_logps, dim=0).view(B, S)
    else:
        logits, _, _ = model(input_ids)
        log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
        token_logps = torch.gather(log_probs, 2, targets.unsqueeze(-1)).squeeze(-1)

    seq_sum = (token_logps * mask).sum(dim=-1)
    if normalize_length:
        lengths = mask.sum(dim=-1).clamp(min=1.0)
        return seq_sum / lengths
    return seq_sum


def dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = policy_logratios - ref_logratios
    return -F.logsigmoid(beta * logits).mean()


def simpo_loss(chosen_avg_logps, rejected_avg_logps, beta=2.0, gamma=0.5):
    margin = beta * (chosen_avg_logps - rejected_avg_logps) - float(gamma)
    return -F.logsigmoid(margin).mean()


def orpo_loss(chosen_avg_logps, rejected_avg_logps, lambda_or=0.1):
    nll_loss = -chosen_avg_logps.mean()
    log_p_c = chosen_avg_logps.clamp(max=-1e-6)
    log_p_r = rejected_avg_logps.clamp(max=-1e-6)
    log_odds_c = log_p_c - torch.log1p(-torch.exp(log_p_c).clamp(max=1.0 - 1e-6))
    log_odds_r = log_p_r - torch.log1p(-torch.exp(log_p_r).clamp(max=1.0 - 1e-6))
    odds_loss = -F.logsigmoid(log_odds_c - log_odds_r).mean()
    return nll_loss + float(lambda_or) * odds_loss


def train_preference(
    model,
    tokenizer,
    preference_examples,
    device,
    method="simpo",
    epochs=1,
    batch_size=2,
    lr=5e-6,
    beta=2.0,
    gamma=0.5,
    lambda_or=0.1,
    max_seq_len=None,
    use_chunked=False,
    moe_aux_weight=0.0,
):
    if method not in ("simpo", "orpo", "dpo"):
        raise ValueError(f"Unsupported preference method: {method}")

    ref_model = None
    if method == "dpo":
        ref_model = copy.deepcopy(model)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    dataset = PreferenceDataset(preference_examples, tokenizer, max_seq_len=max_seq_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_dpo_collate_fn(tokenizer.pad_id),
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    history = []

    norm_len = method in ("simpo", "orpo")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for chosen_ids, chosen_mask, rejected_ids, rejected_mask in loader:
            chosen_ids = chosen_ids.to(device)
            chosen_mask = chosen_mask.to(device)
            rejected_ids = rejected_ids.to(device)
            rejected_mask = rejected_mask.to(device)

            chosen_logps = compute_sequence_logprobs(
                model, chosen_ids, chosen_mask, normalize_length=norm_len, use_chunked=use_chunked
            )
            rejected_logps = compute_sequence_logprobs(
                model, rejected_ids, rejected_mask, normalize_length=norm_len, use_chunked=use_chunked
            )

            if method == "simpo":
                loss = simpo_loss(chosen_logps, rejected_logps, beta=beta, gamma=gamma)
            elif method == "orpo":
                loss = orpo_loss(chosen_logps, rejected_logps, lambda_or=lambda_or)
            else:
                with torch.no_grad():
                    ref_c = compute_sequence_logprobs(ref_model, chosen_ids, chosen_mask, use_chunked=use_chunked)
                    ref_r = compute_sequence_logprobs(ref_model, rejected_ids, rejected_mask, use_chunked=use_chunked)
                loss = dpo_loss(chosen_logps, rejected_logps, ref_c, ref_r, beta=beta)

            if moe_aux_weight > 0:
                loss = loss + moe_aux_weight * model.moe_aux_loss()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        avg_loss = epoch_loss / max(len(loader), 1)
        history.append(avg_loss)
        print(f"{method.upper()} epoch", epoch, "avg loss:", avg_loss)

    return model, history


def train_dpo(
    model,
    tokenizer,
    preference_examples,
    device,
    epochs=1,
    batch_size=4,
    lr=5e-6,
    beta=0.1,
    moe_aux_weight=0.0,
):
    return train_preference(
        model,
        tokenizer,
        preference_examples,
        device,
        method="dpo",
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        beta=beta,
        moe_aux_weight=moe_aux_weight,
    )
