import sys
import time
import torch
sys.path.insert(0, "gptpkg")
from gptmodel.transplant import transplant_weights
from gptmodel.model import build_model

donor = "checkpoints/qwen2.5_coder_1.5b/model.safetensors"
out = "checkpoints/qwen2.5_coder_1.5b_transplanted.pt"

print("Starting weight transplantation...")
t0 = time.time()
cfg = transplant_weights(donor, out)
t1 = time.time()
print(f"Transplantation complete in {t1 - t0:.2f}s")
print("Transplanted config:", cfg)

print("Instantiating model from transplanted config...")
ckpt = torch.load(out, map_location="cpu")
state_dict = ckpt.pop("model_state_dict")

model = build_model(**ckpt)
incompatible = model.load_state_dict(state_dict, strict=True)
print("Model loaded with strict=True! Incompatible keys:", incompatible)
print(f"Total model parameters: {sum(p.numel() for p in model.parameters()):,}")

x = torch.randint(100, 1000, (1, 8))
with torch.no_grad():
    logits, keys, values = model(x)
print("Forward pass successful! Logits shape:", logits.shape)
