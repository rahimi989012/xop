import json
import os
import re
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gptmodel.model import build_model
from gptmodel.tokenizer import QwenTokenizer

def test_capabilities(ckpt_path=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = QwenTokenizer.load("checkpoints/qwen2.5_coder_1.5b")

    if ckpt_path is None:
        if os.path.exists("checkpoints/qwen2.5_coder_gold25k_best.pt"):
            ckpt_path = "checkpoints/qwen2.5_coder_gold25k_best.pt"
        else:
            ckpt_path = "checkpoints/qwen2.5_coder_1.5b_transplanted.pt"

    print(f"Loading model checkpoint from {ckpt_path} onto {device}...")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.pop("model_state_dict")

    model = build_model(**ckpt, device=device)
    model.load_state_dict(state_dict)
    if device == "cuda":
        model.bfloat16()
    model.eval()

    test_cases = [
        ("Reasoning (DeepSeek-R1 <think>)", "<|im_start|>user\nWrite an efficient Python function to check if two strings are anagrams.<|im_end|>\n<|im_start|>assistant\n"),
        ("Terminal / PowerShell Execution", "<|im_start|>user\nTask: Find all files modified in the last 24 hours in the workspace.\nPlease run the necessary terminal command.<|im_end|>\n<|im_start|>assistant\n"),
        ("Function Calling / Tool Routing", "<|im_start|>user\nAvailable tools:\n- get_stock_price: arguments {\"symbol\": \"string\"}\n\nQuery: What is the current price of NVDA?<|im_end|>\n<|im_start|>assistant\n"),
        ("Autonomous Agent Trajectory", "<|im_start|>user\nTask: Fix the bug in utils.py so that calculate_sum() returns correct total.\n```\ndef calculate_sum(nums):\n    return sum(nums) - 1\n```<|im_end|>\n<|im_start|>assistant\n"),
        ("SWE-Gym-Lite Patch", "<|im_start|>user\nRepository: requests/requests\nIssue: KeyError on missing Content-Type header in response parser.\nPlease provide unified diff.<|im_end|>\n<|im_start|>assistant\n")
    ]

    print("\n" + "="*70)
    print("GOLD 25K MODEL CAPABILITY EVALUATION")
    print("="*70)

    results = {}

    for name, prompt in test_cases:
        print(f"\n--- [Test: {name}] ---")
        tokens = tok.encode(prompt)
        input_ids = torch.tensor([tokens], device=device)

        generated = []
        with torch.no_grad():
            curr = input_ids
            for step in range(50):
                logits, _, _ = model(curr)
                next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
                if next_token in (tok.eos_id, tok.pad_id):
                    break
                generated.append(next_token)
                curr = torch.cat([curr, torch.tensor([[next_token]], device=device)], dim=1)

        output_str = tok.decode(generated)
        print("Model Response:\n" + output_str.strip())
        results[name] = output_str.strip()

    print("\n" + "="*70)
    print("ALL 5 CAPABILITY TESTS COMPLETED")
    print("="*70)
    return results

if __name__ == "__main__":
    test_capabilities()
