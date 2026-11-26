import copy

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def build_dpo_example(tokenizer, prompt, completion):
    prompt_ids = tokenizer.encode("<user>" + prompt.strip() + "</user><assistant>", add_sos_eos=False)
    prompt_ids = [tokenizer.sos_id] + prompt_ids

    completion_ids = tokenizer.encode(completion.strip(), add_sos_eos=False) + [tokenizer.eos_id]

    input_ids = prompt_ids + completion_ids
    completion_mask = [0] * len(prompt_ids) + [1] * len(completion_ids)

    return input_ids, completion_mask


class PreferenceDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        chosen_ids, chosen_mask = build_dpo_example(self.tokenizer, example["prompt"], example["chosen"])
        rejected_ids, rejected_mask = build_dpo_example(self.tokenizer, example["prompt"], example["rejected"])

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


def compute_sequence_logprobs(model, input_ids, completion_mask):
    logits, _, _ = model(input_ids)

    log_probs = F.log_softmax(logits[:, :-1], dim=-1)

    targets = input_ids[:, 1:]

    token_logps = torch.gather(log_probs, 2, targets.unsqueeze(-1)).squeeze(-1)

    mask = completion_mask[:, 1:].float()

    return (token_logps * mask).sum(dim=-1)


def dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps

    logits = policy_logratios - ref_logratios

    return -F.logsigmoid(beta * logits).mean()


def train_dpo(
    model, tokenizer, preference_examples, device,
    epochs=1, batch_size=4, lr=5e-6, beta=0.1, moe_aux_weight=0.0,
):
    ref_model = copy.deepcopy(model)
    ref_model.eval()

    for param in ref_model.parameters():
        param.requires_grad_(False)

    dataset = PreferenceDataset(preference_examples, tokenizer)

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=make_dpo_collate_fn(tokenizer.pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()

    history = []

    for epoch in range(epochs):
        epoch_loss = 0.0

        for chosen_ids, chosen_mask, rejected_ids, rejected_mask in loader:
            chosen_ids = chosen_ids.to(device)
            chosen_mask = chosen_mask.to(device)
            rejected_ids = rejected_ids.to(device)
            rejected_mask = rejected_mask.to(device)

            policy_chosen_logps = compute_sequence_logprobs(model, chosen_ids, chosen_mask)
            policy_rejected_logps = compute_sequence_logprobs(model, rejected_ids, rejected_mask)

            with torch.no_grad():
                ref_chosen_logps = compute_sequence_logprobs(ref_model, chosen_ids, chosen_mask)
                ref_rejected_logps = compute_sequence_logprobs(ref_model, rejected_ids, rejected_mask)

            loss = dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=beta)

            if moe_aux_weight > 0:
                loss = loss + moe_aux_weight * model.moe_aux_loss()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        history.append(avg_loss)
        print("DPO epoch", epoch, "avg loss:", avg_loss)

    return model, history
