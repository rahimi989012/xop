import torch
import torch.nn.functional as F


class SequenceState:
    def __init__(self, request_id, prompt_ids, max_new_tokens=100, temperature=0.0):
        self.request_id = request_id
        self.prompt_ids = list(prompt_ids)
        self.generated_ids = []
        self.prefill_offset = 0
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.past_keys = None
        self.past_values = None
        self.is_finished = False

    @property
    def is_prefilled(self):
        return self.prefill_offset >= len(self.prompt_ids)


class ContinuousBatchEngine:
    def __init__(self, model, tokenizer, chunk_size=64, max_batch_size=8, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.max_batch_size = max_batch_size
        self.device = device
        self.active_sequences = {}
        self.finished_sequences = {}

    def add_request(self, request_id, prompt_ids, max_new_tokens=100, temperature=0.0):
        seq = SequenceState(
            request_id=request_id,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        self.active_sequences[request_id] = seq

    def is_empty(self):
        return len(self.active_sequences) == 0

    def step(self):
        if self.is_empty():
            return {"generated": {}, "finished": []}

        generated_tokens = {}
        finished_ids = []

        prefill_candidates = [
            seq for seq in self.active_sequences.values() if not seq.is_prefilled
        ]
        if prefill_candidates:
            seq = prefill_candidates[0]
            start = seq.prefill_offset
            end = min(len(seq.prompt_ids), start + self.chunk_size)
            chunk = seq.prompt_ids[start:end]
            chunk_tensor = torch.tensor([chunk], dtype=torch.long, device=self.device)

            logits, new_pk, new_pv = self.model(
                chunk_tensor,
                past_keys=seq.past_keys,
                past_values=seq.past_values,
            )
            seq.past_keys = new_pk
            seq.past_values = new_pv
            seq.prefill_offset = end

            if seq.is_prefilled:
                last_logits = logits[:, -1, :]
                if seq.temperature == 0.0:
                    next_token = torch.argmax(last_logits, dim=-1).item()
                else:
                    probs = F.softmax(last_logits / seq.temperature, dim=-1)
                    next_token = torch.multinomial(probs, 1).item()
                seq.generated_ids.append(next_token)
                generated_tokens[seq.request_id] = next_token
                if next_token == self.tokenizer.eos_id or len(seq.generated_ids) >= seq.max_new_tokens:
                    seq.is_finished = True
                    finished_ids.append(seq.request_id)
            return {"generated": generated_tokens, "finished": finished_ids}

        decoding_seqs = [
            seq for seq in self.active_sequences.values() if seq.is_prefilled and not seq.is_finished
        ][: self.max_batch_size]

        for seq in decoding_seqs:
            last_tok = seq.generated_ids[-1]
            input_tensor = torch.tensor([[last_tok]], dtype=torch.long, device=self.device)
            logits, new_pk, new_pv = self.model(
                input_tensor,
                past_keys=seq.past_keys,
                past_values=seq.past_values,
            )
            seq.past_keys = new_pk
            seq.past_values = new_pv

            next_logit = logits[:, -1, :]
            if seq.temperature == 0.0:
                next_tok = torch.argmax(next_logit, dim=-1).item()
            else:
                probs = F.softmax(next_logit / seq.temperature, dim=-1)
                next_tok = torch.multinomial(probs, 1).item()

            seq.generated_ids.append(next_tok)
            generated_tokens[seq.request_id] = next_tok

            if next_tok == self.tokenizer.eos_id or len(seq.generated_ids) >= seq.max_new_tokens:
                seq.is_finished = True
                finished_ids.append(seq.request_id)

        for fid in finished_ids:
            self.finished_sequences[fid] = self.active_sequences.pop(fid)

        return {"generated": generated_tokens, "finished": finished_ids}

