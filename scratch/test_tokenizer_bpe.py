import json
import re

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

def tokenize_piece(piece):
    encoded = "".join(b2u[b] for b in piece.encode("utf-8"))
    bpe_tokens = bpe(encoded)
    return [vocab[t] for t in bpe_tokens if t in vocab]

text = "def quicksort(arr):"
tokens = []
for m in pat.finditer(text):
    tokens.extend(tokenize_piece(m.group()))

print("Input text:", repr(text))
print("Tokens:", tokens)
print("Decoded back:", [inv_vocab[t] for t in tokens])
