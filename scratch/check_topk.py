import json
import torch
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.model import build_model

with open("checkpoints/qwen2.5_coder_1.5b/vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)
id2token = {v: k for k, v in vocab.items()}

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("checkpoints/qwen2.5_coder_1.5b_transplanted.pt", map_location="cpu")
state_dict = ckpt.pop("model_state_dict")

model = build_model(**ckpt, device=device)
model.load_state_dict(state_dict)
if device == "cuda":
    model.bfloat16()
model.eval()

prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\ndef quicksort(arr):<|im_end|>\n<|im_start|>assistant\n"
tokens = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 759, 13240, 1007, 28, 151645, 198, 151644, 77091, 198]
input_ids = torch.tensor([tokens], device=device)

with torch.no_grad():
    logits, _, _ = model(input_ids)
    last_logits = logits[0, -1, :]
    probs = torch.softmax(last_logits.float(), dim=-1)
    topk_vals, topk_inds = torch.topk(probs, 10)

print("Top 10 predicted next tokens:")
for val, ind in zip(topk_vals, topk_inds):
    idx = ind.item()
    tok_str = id2token.get(idx, f"ID:{idx}")
    print(f"  {idx:6d} ({val.item()*100:5.2f}%): {repr(tok_str)}")
