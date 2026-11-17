import torch
import sys
from safetensors.torch import load_file
sys.path.insert(0, "gptpkg")
from gptmodel.model import build_model

raw = load_file("checkpoints/qwen2.5_coder_1.5b/model.safetensors")

emb = raw["model.embed_tokens.weight"]
ln1_w = raw["model.layers.0.input_layernorm.weight"]
q_w = raw["model.layers.0.self_attn.q_proj.weight"]
q_b = raw["model.layers.0.self_attn.q_proj.bias"]

x_tok = torch.tensor([[100, 200, 300]])
x = torch.embedding(emb, x_tok)

import torch.nn.functional as F
x_norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * ln1_w
q_manual = F.linear(x_norm, q_w, q_b)

ckpt = torch.load("checkpoints/qwen2.5_coder_1.5b_transplanted.pt", map_location="cpu")
state_dict = ckpt.pop("model_state_dict")

model = build_model(**ckpt)
model.load_state_dict(state_dict)
model.bfloat16()

with torch.no_grad():
    x_model = model.token_embedding(x_tok)
    norm1_out = model.blocks[0].norm1(x_model)
    q_model = model.blocks[0].self_attention.queries(norm1_out)

diff_emb = (x - x_model).abs().max().item()
diff_norm = (x_norm - norm1_out).abs().max().item()
diff_q = (q_manual - q_model).abs().max().item()

print(f"Diff embedding: {diff_emb}")
print(f"Diff RMSNorm:   {diff_norm}")
print(f"Diff Q proj:    {diff_q}")
