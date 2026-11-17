import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.model import SwiGLU

raw = load_file("checkpoints/qwen2.5_coder_1.5b/model.safetensors")

gate_w = raw["model.layers.0.mlp.gate_proj.weight"]
up_w = raw["model.layers.0.mlp.up_proj.weight"]
down_w = raw["model.layers.0.mlp.down_proj.weight"]

x = torch.randn(1, 4, 1536, dtype=torch.bfloat16)

# HF computation
hf_gate = F.linear(x, gate_w)
hf_up = F.linear(x, up_w)
hf_out = F.linear(F.silu(hf_gate) * hf_up, down_w)

# Our SwiGLU
swiglu = SwiGLU(1536, 8960).to(torch.bfloat16)
swiglu.w1.weight.data.copy_(gate_w)
swiglu.w2.weight.data.copy_(up_w)
swiglu.w3.weight.data.copy_(down_w)

our_out = swiglu(x)

diff = (hf_out - our_out).abs().max().item()
print("MLP difference vs Hugging Face:", diff)
