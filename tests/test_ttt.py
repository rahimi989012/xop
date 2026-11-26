import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from gptmodel.core.model import build_model
from gptmodel.training.ttt import PolicyOfThoughtsTrainer, TransientAdapterManager, TransientLoRALinear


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


def test_trainer_adapt_from_execution():
    m = build_model(vocab_size=128, pad_id=0, embed_size=64, num_layers=2, heads=4)

    class _SimpleTok:
        pad_id = 0
        sos_id = 1
        eos_id = 2

        def encode(self, s, add_sos_eos=False):
            return [max(3, ord(c) % 120) for c in s[:16]]

    TransientAdapterManager.attach(m, rank=4, alpha=8.0)
    trainer = PolicyOfThoughtsTrainer(m, lr=1e-3, tokenizer=_SimpleTok())
    loss = trainer.adapt_from_execution("def solve():", "    return 42", success=True, steps=2)
    assert isinstance(loss, float)
    TransientAdapterManager.detach(m)
    assert not any(isinstance(mod, TransientLoRALinear) for mod in m.modules())


if __name__ == "__main__":
    test_transient_adapter_lifecycle()
    test_trainer_adapt_from_execution()
    print("all ttt tests passed")
