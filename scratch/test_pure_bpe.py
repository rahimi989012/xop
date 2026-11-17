import json
import time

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

with open("checkpoints/qwen2.5_coder_1.5b/vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

with open("checkpoints/qwen2.5_coder_1.5b/merges.txt", "r", encoding="utf-8") as f:
    merges_lines = [line.strip().split() for line in f if line.strip() and not line.startswith("#")]
bpe_ranks = {tuple(m): i for i, m in enumerate(merges_lines)}

def get_pairs(word):
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs

def bpe(token, bpe_ranks, cache={}):
    if token in cache:
        return cache[token]
    word = tuple(token)
    pairs = get_pairs(word)
    if not pairs:
        return token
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
        pairs = get_pairs(word)
    cache[token] = word
    return word

text = "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)"
encoded_text = "".join(b2u[b] for b in text.encode("utf-8"))

t0 = time.time()
tokens = []
for word in encoded_text.split(" "):
    if word:
        bpe_tokens = bpe("Ġ" + word, bpe_ranks)
        tokens.extend(vocab[t] for t in bpe_tokens if t in vocab)
t1 = time.time()
print(f"Encoded {len(tokens)} tokens in {t1 - t0:.4f}s")
print("Decoded:")
chars = "".join(list(vocab.keys())[list(vocab.values()).index(t)] for t in tokens)
print("Decoded string matches:", "".join(chr(u2b[c]) for c in chars if c in u2b))
