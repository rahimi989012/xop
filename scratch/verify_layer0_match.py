import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.model import build_model

raw = load_file("checkpoints/qwen2.5_coder_1.5b/model.safetensors")

ckpt = torch.load("checkpoints/qwen2.5_coder_1.5b_transplanted.pt", map_location="cpu")
state_dict = ckpt.pop("model_state_dict")

model = build_model(**ckpt)
model.load_state_dict(state_dict)
model.bfloat16()
model.eval()

x = torch.randn(1, 4, 1536, dtype=torch.bfloat16)

# Test Layer 0 in model
with torch.no_grad():
    out, _, _ = model.blocks[0](x, is_causal=True)

print("Layer 0 forward pass succeeded! Output shape:", out.shape, "mean:", out.mean().item(), "std:", out.std().item())
