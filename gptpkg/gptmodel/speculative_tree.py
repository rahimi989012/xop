import torch
import torch.nn as nn
import torch.nn.functional as F


class Eagle2DraftHead(nn.Module):
    def __init__(self, embed_size, vocab_size, hidden_size=None):
        super().__init__()
        self.embed_size = embed_size
        self.vocab_size = vocab_size
        h_dim = hidden_size or embed_size

        self.fc = nn.Sequential(
            nn.Linear(vocab_size + embed_size, h_dim, bias=False),
            nn.SiLU(),
            nn.Linear(h_dim, vocab_size, bias=False),
        )
        self.norm = nn.RMSNorm(vocab_size)
        self.lm_head = nn.Linear(vocab_size, vocab_size, bias=False)

    def forward(self, hidden_state, token_embed):
        combined = torch.cat([hidden_state, token_embed], dim=-1)
        next_h = self.fc(combined)
        normed = self.norm(next_h)
        logits = self.lm_head(normed)
        return next_h, logits


class DynamicTreeDraftEngine:
    def __init__(self, draft_head, token_embed_fn, max_tree_size=8, threshold=0.15):
        self.draft_head = draft_head
        self.token_embed_fn = token_embed_fn
        self.max_tree_size = max_tree_size
        self.threshold = threshold

    def build_draft_tree(self, initial_hidden, initial_token_id, depth=3):
        B = initial_hidden.size(0)
        device = initial_hidden.device

        tree_tokens = [initial_token_id]
        tree_parents = [-1]
        tree_depths = [0]
        nodes = [(0, initial_hidden, initial_token_id)]

        for d in range(1, depth + 1):
            next_nodes = []
            for parent_idx, h, tok_id in nodes:
                tok_tensor = torch.tensor([[tok_id]], device=device)
                t_emb = self.token_embed_fn(tok_tensor)
                next_h, logits = self.draft_head(h, t_emb)
                probs = F.softmax(logits[:, -1, :], dim=-1)

                top_vals, top_ids = torch.topk(probs, k=2, dim=-1)
                for val, tid in zip(top_vals[0], top_ids[0]):
                    if val.item() >= self.threshold or len(tree_tokens) < 2:
                        idx = len(tree_tokens)
                        tree_tokens.append(tid.item())
                        tree_parents.append(parent_idx)
                        tree_depths.append(d)
                        next_nodes.append((idx, next_h, tid.item()))
                        if len(tree_tokens) >= self.max_tree_size:
                            break
                if len(tree_tokens) >= self.max_tree_size:
                    break
            nodes = next_nodes
            if not nodes or len(tree_tokens) >= self.max_tree_size:
                break

        N = len(tree_tokens)
        tree_mask = torch.zeros((N, N), dtype=torch.bool, device=device)
        for i in range(N):
            curr = i
            while curr != -1:
                tree_mask[i, curr] = True
                curr = tree_parents[curr]

        return tree_tokens, tree_parents, tree_mask

    def verify_tree(self, target_logits, tree_tokens, tree_parents):
        N = len(tree_tokens)
        accepted = [tree_tokens[0]]
        curr = 0

        target_preds = target_logits.argmax(dim=-1).squeeze(0)
        for child in range(1, N):
            if tree_parents[child] == curr:
                expected_token = tree_tokens[child]
                pred_token = target_preds[curr].item()
                if expected_token == pred_token:
                    accepted.append(expected_token)
                    curr = child
                else:
                    accepted.append(pred_token)
                    break
        return accepted


def generate_eagle2_speculative(
    model,
    draft_head,
    prompt_ids,
    max_new_tokens=64,
    max_tree_size=6,
    temperature=0.7,
):
    device = prompt_ids.device
    curr_ids = prompt_ids.clone()
    embed_fn = getattr(model, "token_embedding", None)
    if embed_fn is None:
        embed_fn = getattr(model, "embed", None)
    if embed_fn is None and hasattr(model, "tok_embeddings"):
        embed_fn = model.tok_embeddings

    engine = DynamicTreeDraftEngine(
        draft_head=draft_head,
        token_embed_fn=embed_fn,
        max_tree_size=max_tree_size,
    )

    generated = 0
    with torch.no_grad():
        while generated < max_new_tokens:
            logits, _, _ = model(curr_ids)
            last_hidden = logits[:, -1:, :]
            last_tok = curr_ids[:, -1].item()

            tree_tokens, tree_parents, tree_mask = engine.build_draft_tree(
                initial_hidden=last_hidden,
                initial_token_id=last_tok,
                depth=3,
            )

            if len(tree_tokens) <= 1:
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                curr_ids = torch.cat([curr_ids, next_tok], dim=1)
                generated += 1
                continue

            draft_tensor = torch.tensor([tree_tokens[1:]], device=device)
            target_input = torch.cat([curr_ids, draft_tensor], dim=1)
            target_out, _, _ = model(target_input)

            verify_slice = target_out[:, -len(tree_tokens):, :]
            accepted = engine.verify_tree(verify_slice, tree_tokens, tree_parents)

            accepted_tensor = torch.tensor([accepted[1:]], device=device)
            if accepted_tensor.size(1) > 0:
                curr_ids = torch.cat([curr_ids, accepted_tensor], dim=1)
                generated += accepted_tensor.size(1)
            else:
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                curr_ids = torch.cat([curr_ids, next_tok], dim=1)
                generated += 1

    return curr_ids


class Eagle3DraftHead(nn.Module):
    def __init__(self, embed_size, vocab_size, hidden_size=None, num_fused_layers=3):
        super().__init__()
        self.embed_size = embed_size
        self.vocab_size = vocab_size
        self.num_fused_layers = num_fused_layers
        h_dim = hidden_size or embed_size

        self.feature_fusion = nn.Linear(embed_size * num_fused_layers, embed_size, bias=False)
        self.fc = nn.Sequential(
            nn.Linear(embed_size * 2, h_dim, bias=False),
            nn.SiLU(),
            nn.Linear(h_dim, embed_size, bias=False),
        )
        self.norm = nn.RMSNorm(embed_size)
        self.lm_head = nn.Linear(embed_size, vocab_size, bias=False)

    def fuse_features(self, hidden_layers):
        if len(hidden_layers) >= self.num_fused_layers:
            picks = [
                hidden_layers[0],
                hidden_layers[len(hidden_layers) // 2],
                hidden_layers[-1],
            ]
        else:
            picks = [hidden_layers[-1]] * self.num_fused_layers
        cat = torch.cat([p[:, -1:, :] for p in picks], dim=-1)
        return self.feature_fusion(cat)

    def forward(self, fused_hidden, token_embed):
        combined = torch.cat([fused_hidden, token_embed], dim=-1)
        next_h = self.fc(combined)
        normed = self.norm(next_h)
        logits = self.lm_head(normed)
        return next_h, logits


@torch.no_grad()
def generate_eagle3_speculative(
    model,
    draft_head,
    prompt_ids,
    max_new_tokens=64,
    max_tree_size=6,
):
    device = prompt_ids.device
    curr_ids = prompt_ids.clone()
    embed_fn = getattr(model, "token_embedding", None)
    if embed_fn is None:
        embed_fn = getattr(model, "embed", None)

    engine = DynamicTreeDraftEngine(
        draft_head=draft_head,
        token_embed_fn=embed_fn,
        max_tree_size=max_tree_size,
    )

    generated = 0
    while generated < max_new_tokens:
        res = model(curr_ids, return_hidden_layers=True)
        if len(res) == 4:
            logits, _, _, hidden_layers = res
            fused_h = draft_head.fuse_features(hidden_layers)
        else:
            logits, _, _ = res
            fused_h = embed_fn(curr_ids[:, -1:])

        last_tok = curr_ids[:, -1].item()
        tree_tokens, tree_parents, _ = engine.build_draft_tree(
            initial_hidden=fused_h,
            initial_token_id=last_tok,
            depth=3,
        )

        if len(tree_tokens) <= 1:
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, next_tok], dim=1)
            generated += 1
            continue

        draft_tensor = torch.tensor([tree_tokens[1:]], device=device)
        target_input = torch.cat([curr_ids, draft_tensor], dim=1)
        target_res = model(target_input)
        target_out = target_res[0]

        verify_slice = target_out[:, -len(tree_tokens):, :]
        accepted = engine.verify_tree(verify_slice, tree_tokens, tree_parents)

        accepted_tensor = torch.tensor([accepted[1:]], device=device)
        if accepted_tensor.size(1) > 0:
            curr_ids = torch.cat([curr_ids, accepted_tensor], dim=1)
            generated += accepted_tensor.size(1)
        else:
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            curr_ids = torch.cat([curr_ids, next_tok], dim=1)
            generated += 1

    return curr_ids
