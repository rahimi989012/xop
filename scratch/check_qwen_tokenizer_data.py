import json

with open("checkpoints/qwen2.5_coder_1.5b/vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

print("Vocab size:", len(vocab))
print("Sample tokens:")
for k in list(vocab.keys())[:15]:
    print(repr(k), vocab[k])

with open("checkpoints/qwen2.5_coder_1.5b/merges.txt", "r", encoding="utf-8") as f:
    merges = [line.strip() for line in f if line.strip() and not line.startswith("#")]

print("Merges count:", len(merges))
print("Sample merges:", merges[:5])
