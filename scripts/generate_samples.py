import json
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gptmodel.generation import generate
from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer


def test_model():
    from pathlib import Path
    tok_path = "data/tokenizer_20k.model"
    ckpt_path = "checkpoints/agent_coder_25k_best.pt" if Path("checkpoints/agent_coder_25k_best.pt").exists() else "checkpoints/agent_coder_20k_best.pt"
    cfg_path = "checkpoints/agent_coder_25k_config.json" if Path("checkpoints/agent_coder_25k_config.json").exists() else "checkpoints/agent_coder_20k_config.json"

    tokenizer = Tokenizer.load(tok_path)

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(**config, device=device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    prompts = [
        "<user>\nWrite a Python function to reverse a string.\n</user>\n<assistant>\n",
        "<user>\nCreate a PowerShell command to list all running processes sorted by memory.\n</user>\n<assistant>\n",
        "<user>\nWrite a bash script to check if a port 8080 is listening.\n</user>\n<assistant>\n",
        "<user>\nFix the bug in this function:\ndef add(a, b):\n    return a - b\n</user>\n<assistant>\n<think>\n",
        "<user>\nCall the list_files tool for the current directory.\n</user>\n<assistant>\n",
    ]

    for i, p in enumerate(prompts, 1):
        prompt_ids = torch.tensor(
            [[tokenizer.sos_id] + tokenizer.encode(p, add_sos_eos=False)],
            dtype=torch.long,
            device=device,
        )

        gen_tokens = generate(
            model=model,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=90,
            temperature=0.6,
            top_p=0.85,
            repetition_penalty=1.15,
        )

        output_text = tokenizer.decode(gen_tokens)

        print(f"==================================================")
        print(f"TEST CASE #{i}")
        print(f"==================================================")
        print(f"--- INPUT PROMPT ---")
        print(p.strip())
        print(f"--- MODEL OUTPUT ---")
        print(output_text.strip())
        print()


if __name__ == "__main__":
    test_model()
