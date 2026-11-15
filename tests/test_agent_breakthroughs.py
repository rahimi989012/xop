import json
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "gptpkg"))

from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer
from myagent.models import LocalGPTProvider
from myagent.roles import MctsAgentOrchestrator, MctsNode


def test_agent_xgrammar():
    tok = Tokenizer.load("data/tokenizer_20k.model")
    model = build_model(vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64, num_layers=2, heads=4)
    provider = LocalGPTProvider(model=model, tokenizer=tok, device="cpu", max_new_tokens=10)
    provider.install_xgrammar(valid_tools=["read_file", "edit_file"])
    assert provider.logits_processor is not None


def test_agent_mtp_provider():
    tok = Tokenizer.load("data/tokenizer_20k.model")
    model = build_model(vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64, num_layers=2, heads=4, num_mtp_depth=1)
    provider = LocalGPTProvider(model=model, tokenizer=tok, device="cpu", max_new_tokens=5)
    out = provider.generate("hello")
    assert isinstance(out, str)


def test_agent_mcts_prm(tmp_path):
    class DummyModel:
        def __init__(self):
            self.turn = 0

        def chat(self, messages):
            self.turn += 1
            if self.turn % 2 == 1:
                return "1. inspect\n2. finish"
            return json.dumps({"type": "final", "content": "done"})

        def generate(self, prompt):
            return self.chat([])

    model = DummyModel()
    orch = MctsAgentOrchestrator(workspace=tmp_path, model=model, max_simulations=2, branch_factor=1)
    state = orch.run("test task")
    assert state.status == "done"


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        test_agent_xgrammar()
        test_agent_mtp_provider()
        test_agent_mcts_prm(Path(tmp))
    print("all agent breakthrough tests passed")
