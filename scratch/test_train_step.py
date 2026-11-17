import torch
import sys
sys.path.insert(0, "gptpkg")
from gptmodel.model import build_model
from gptmodel.zero import OffloadAdamW

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

ckpt = torch.load("checkpoints/qwen2.5_coder_1.5b_transplanted.pt", map_location="cpu")
state_dict = ckpt.pop("model_state_dict")

ckpt["use_checkpointing"] = True

model = build_model(**ckpt, device=device)
model.load_state_dict(state_dict)
model.bfloat16()
model.train()

allocated = torch.cuda.memory_allocated() / (1024 * 1024)
reserved = torch.cuda.memory_reserved() / (1024 * 1024)
print(f"Model loaded VRAM: allocated={allocated:.1f} MB, reserved={reserved:.1f} MB")

trainable_params = [p for p in model.parameters() if p.requires_grad]
print(f"Trainable params: {len(trainable_params)} tensors, {sum(p.numel() for p in trainable_params):,} weights")

optimizer = OffloadAdamW(trainable_params, lr=1e-5)

x = torch.randint(100, 5000, (1, 256), device=device)
targets = torch.randint(100, 5000, (1, 256), device=device)

print("Starting forward pass with bfloat16 + activation checkpointing...")
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    logits, _, _ = model(x)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

print(f"Loss: {loss.item():.4f}")
allocated_fwd = torch.cuda.memory_allocated() / (1024 * 1024)
print(f"Post-forward VRAM: allocated={allocated_fwd:.1f} MB")

print("Starting backward pass...")
loss.backward()
allocated_bwd = torch.cuda.memory_allocated() / (1024 * 1024)
print(f"Post-backward VRAM: allocated={allocated_bwd:.1f} MB")

print("Starting OffloadAdamW optimizer step...")
optimizer.step()
optimizer.zero_grad()
print("Optimizer step complete!")
allocated_opt = torch.cuda.memory_allocated() / (1024 * 1024)
print(f"Post-optimizer VRAM: allocated={allocated_opt:.1f} MB")
print("Full 1.54B parameter train step verified successfully!")
