import json
from pathlib import Path

from myagent.agent import CodingAgent
from myagent.models import FakeProvider, LocalGPTProvider


def run_demo():
    workspace = Path("demo_workspace")
    workspace.mkdir(exist_ok=True)
    (workspace / "buggy.py").write_text("def add(a, b):\n    return a - b\n")

    checkpoint = Path("ultrachat_gpt_final.pt")
    tokenizer_model = Path("tokenizer/sp.model")

    if checkpoint.exists() and tokenizer_model.exists():
        print(f"loading local gptpkg model from {checkpoint}")
        model = LocalGPTProvider(checkpoint, tokenizer_model_path=tokenizer_model)
    else:
        print("no local checkpoint found: using a scripted fake model so the loop and tools still run for real")
        print("this proves the mechanics work, not that the model is smart - train a gptpkg model first for real decisions")
        script = [
            "1. read buggy.py\n2. fix the bug\n3. verify\n4. finish",
            json.dumps({"type": "tool", "tool": "read_file", "arguments": {"path": "buggy.py"}}),
            json.dumps({"type": "tool", "tool": "edit_file", "arguments": {
                "path": "buggy.py", "old": "return a - b", "new": "return a + b"
            }}),
            json.dumps({"type": "tool", "tool": "run_python", "arguments": {
                "code": "import sys; sys.path.insert(0, '.'); from buggy import add; assert add(2, 3) == 5; print('ok')"
            }}),
            json.dumps({"type": "final", "content": "Fixed add() to use + instead of -; verification passed."}),
        ]
        model = FakeProvider(script)

    agent = CodingAgent(workspace=workspace, model=model)
    state = agent.run("Find and fix the bug in buggy.py, then verify the fix actually works.")

    print()
    print("status:", state.status)
    print("final answer:", state.final_answer)
    print("files changed:", state.files_changed)
    print("iterations used:", state.current_step + 1)
    print("buggy.py now reads:")
    print((workspace / "buggy.py").read_text())


if __name__ == "__main__":
    run_demo()
