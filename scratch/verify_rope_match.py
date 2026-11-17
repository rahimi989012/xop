import torch
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.model import RotaryEmbedding

dim = 128
seq_len = 4
base = 1000000.0

rope = RotaryEmbedding(dim, base=base, interleaved=False)

inv_freq_hf = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
t_hf = torch.arange(seq_len).float()
freqs_hf = torch.outer(t_hf, inv_freq_hf)
emb_hf = torch.cat((freqs_hf, freqs_hf), dim=-1)
cos_hf = emb_hf.cos().unsqueeze(0).unsqueeze(1)
sin_hf = emb_hf.sin().unsqueeze(0).unsqueeze(1)

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

q = torch.randn(1, 12, seq_len, dim)

q_rot_hf = (q * cos_hf) + (rotate_half(q) * sin_hf)

cos_our, sin_our = rope.get_cos_sin(seq_len, "cpu")
cos_our = cos_our.unsqueeze(0)
sin_our = sin_our.unsqueeze(0)

q_rot_our = rope.apply_rotary(q, cos_our, sin_our)

diff = (q_rot_hf - q_rot_our).abs().max().item()
print("RoPE difference vs Hugging Face:", diff)
