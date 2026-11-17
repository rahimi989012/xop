import json
import re
import time
import torch
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.model import build_model

with open("checkpoints/qwen2.5_coder_1.5b/vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)
inv_vocab = {v: k for k, v in vocab.items()}

with open("checkpoints/qwen2.5_coder_1.5b/merges.txt", "r", encoding="utf-8") as f:
    merges_lines = [line.strip().split() for line in f if line.strip() and not line.startswith("#")]
bpe_ranks = {tuple(m): i for i, m in enumerate(merges_lines)}

def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(n) for n in cs]))

b2u = bytes_to_unicode()
u2b = {v: k for k, v in b2u.items()}

pat = re.compile(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?[^\W\d_]+|\d| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")

def bpe(token, cache={}):
    if token in cache:
        return cache[token]
    word = tuple(token)
    pairs = set(zip(word[:-1], word[1:]))
    if not pairs:
        return [token]
    while True:
        bigram = min(pairs, key=lambda pair: bpe_ranks.get(pair, float("inf")))
        if bigram not in bpe_ranks:
            break
        first, second = bigram
        new_word = []
        i = 0
        while i < len(word):
            try:
                j = word.index(first, i)
                new_word.extend(word[i:j])
                i = j
            except ValueError:
                new_word.extend(word[i:])
                break
            if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                new_word.append(first + second)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        word = tuple(new_word)
        if len(word) == 1:
            break
        pairs = set(zip(word[:-1], word[1:]))
    cache[token] = list(word)
    return cache[token]

def encode_text(text):
    tokens = []
    for m in pat.finditer(text):
        piece = m.group()
        encoded = "".join(b2u[b] for b in piece.encode("utf-8"))
        bpe_tokens = bpe(encoded)
        tokens.extend(vocab[t] for t in bpe_tokens if t in vocab)
    return tokens

def decode_tokens(tokens):
    chars = "".join(inv_vocab.get(t, "") for t in tokens)
    b = bytes([u2b[c] for c in chars if c in u2b])
    return b.decode("utf-8", errors="replace")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading transplanted model to {device}...")

ckpt = torch.load("checkpoints/qwen2.5_coder_1.5b_transplanted.pt", map_location="cpu")
state_dict = ckpt.pop("model_state_dict")

model = build_model(**ckpt, device=device)
model.load_state_dict(state_dict)
if device == "cuda":
    model.bfloat16()
model.eval()

prompt_text = "def fibonacci(n):\n    if n <= 1:\n        return n\n    return "
tokens = encode_text(prompt_text)
input_ids = torch.tensor([tokens], device=device)

print(f"Prompt ({len(tokens)} tokens): {repr(prompt_text)}")
generated = []
with torch.no_grad():
    curr = input_ids
    for step in range(25):
        logits, _, _ = model(curr)
        next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
        if next_token in (151643, 151645):
            break
        generated.append(next_token)
        curr = torch.cat([curr, torch.tensor([[next_token]], device=device)], dim=1)

print("Generated tokens:", generated)
print("Output text:")
print(prompt_text + decode_tokens(generated))
