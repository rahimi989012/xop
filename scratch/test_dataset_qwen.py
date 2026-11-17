import json
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.tokenizer import QwenTokenizer
from gptmodel.data import TextDataset

tok = QwenTokenizer.load("checkpoints/qwen2.5_coder_1.5b")
print(f"Loaded tokenizer with vocab size {tok.vocab_size}")

samples = []
with open("data/val_gold_25k.jsonl", "r", encoding="utf-8") as f:
    for i in range(10):
        samples.append(json.loads(f.readline()))

ds = TextDataset(samples, tok, max_seq_len=256)
print(f"Processed {len(ds)} dataset examples successfully!")
x, y = ds[0]
print("Example 0 input shape:", x.shape, "label shape:", y.shape)
print("Decoded input:", repr(tok.decode(x.tolist()[:30])))
