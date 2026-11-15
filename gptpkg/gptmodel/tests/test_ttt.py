import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "gptpkg"))

import torch
from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer
from gptmodel.ttt import PolicyOfThoughtsTrainer, TransientAdapterManager, TransientLoRALinear
from myagent.models import LocalGPTProvider


def test_transient_adapter_lifecycle():
    m = build_model(vocab_size=80, pad_id=0, embed_size=64, num_layers=2, heads=4)
    init_state = {k: v.clone() for k, v in m.state_dict().items()}

    n = TransientAdapterManager.attach(m, rank=4, alpha=8.0)
    assert n > 0

    mem_bytes = TransientAdapterManager.adapter_memory_bytes(m)
    assert mem_bytes > 0
    assert mem_bytes < 100 * 1024

    params = TransientAdapterManager.get_adapter_params(m)
    assert len(params) == 2 * n

    trainer = PolicyOfThoughtsTrainer(m, lr=1e-3)
    p = torch.tensor([[1, 2, 3]])
    c = torch.tensor([[10, 11, 12]])

    loss_pos = trainer.adapt_step(p, c, reward=1.0)
    assert isinstance(loss_pos, float)

    loss_neg = trainer.adapt_step(p, c, reward=-1.0)
    assert isinstance(loss_neg, float)

    detached = TransientAdapterManager.detach(m)
    assert detached == n
    assert not any(isinstance(mod, TransientLoRALinear) for mod in m.modules())

    for k, v in m.state_dict().items():
        assert torch.allclose(v, init_state[k])


def test_provider_ttt_integration():
    tok = Tokenizer.load("data/tokenizer_20k.model")
    m = build_model(vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=64, num_layers=2, heads=4)
    provider = LocalGPTProvider(model=m, tokenizer=tok, device="cpu", max_new_tokens=10)

    provider.enable_ttt(rank=4)
    assert getattr(provider, "_ttt_trainer", None) is not None

    loss = provider.adapt_from_execution("def solve():", "    return 42", success=True, steps=2)
    assert isinstance(loss, float)

    provider.disable_ttt()
    assert getattr(provider, "_ttt_trainer", None) is None
    assert not any(isinstance(mod, TransientLoRALinear) for mod in m.modules())


if __name__ == "__main__":
    test_transient_adapter_lifecycle()
    test_provider_ttt_integration()
    print("all ttt tests passed")
