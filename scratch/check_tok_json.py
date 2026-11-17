import json

with open("checkpoints/qwen2.5_coder_1.5b/tokenizer.json", "r", encoding="utf-8") as f:
    tok_json = json.load(f)

vocab = tok_json["model"]["vocab"]
print("<|im_start|>:", vocab.get("<|im_start|>"))
print("<|im_end|>:", vocab.get("<|im_end|>"))
print("<|endoftext|>:", vocab.get("<|endoftext|>"))

added = tok_json.get("added_tokens", [])
print(f"Added tokens count: {len(added)}")
for a in added[:5]:
    print(a)
