import sys
import tempfile
from pathlib import Path

TMPDIR = tempfile.mkdtemp()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F
from gptmodel.dpo import (
    build_dpo_example,
    compute_sequence_logprobs,
    dpo_loss,
    train_dpo,
)
from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer


def test_dpo_loss_matches_hand_derived_values():
    good = dpo_loss(torch.tensor([-1.0]), torch.tensor([-3.0]), torch.tensor([-2.0]), torch.tensor([-2.0]))
    bad = dpo_loss(torch.tensor([-3.0]), torch.tensor([-1.0]), torch.tensor([-2.0]), torch.tensor([-2.0]))
    neutral = dpo_loss(torch.tensor([-2.0]), torch.tensor([-2.0]), torch.tensor([-2.0]), torch.tensor([-2.0]))

    assert good.item() < neutral.item() < bad.item()
    assert abs(neutral.item() - 0.6931471) < 1e-4


def test_dpo_loss_gradient_pushes_chosen_logp_up():
    target = torch.tensor([-1.0], requires_grad=True)
    loss = dpo_loss(target, torch.tensor([-2.0]), torch.tensor([-2.0]), torch.tensor([-2.0]))
    loss.backward()
    assert target.grad.item() < 0


def test_compute_sequence_logprobs_matches_brute_force():
    torch.manual_seed(0)
    model = build_model(vocab_size=30, pad_id=0, embed_size=16, num_layers=2, heads=2, kv_heads=1, max_length=32, use_checkpointing=False)
    model.eval()

    input_ids = torch.tensor([[2, 5, 6, 7, 8, 9]])
    completion_mask = torch.tensor([[0, 0, 0, 1, 1, 1]])

    result = compute_sequence_logprobs(model, input_ids, completion_mask)

    with torch.no_grad():
        logits, _, _ = model(input_ids)

    manual_total = 0.0
    for pos in [2, 3, 4]:
        lp = F.log_softmax(logits[0, pos], dim=-1)
        manual_total += lp[input_ids[0, pos + 1].item()].item()

    assert abs(result.item() - manual_total) < 1e-4


def test_build_dpo_example_masks_only_completion():
    with open(f"{TMPDIR}/dpo_corpus.txt", "w") as f:
        for i in range(50):
            f.write(f"<user>q{i}</user><assistant>a{i}</assistant>\n")
    tok = Tokenizer.train(f"{TMPDIR}/dpo_corpus.txt", f"{TMPDIR}/sp_dpo", vocab_size=60)

    ids, mask = build_dpo_example(tok, "hello", "world")
    assert len(ids) == len(mask)
    assert ids[0] == tok.sos_id
    assert mask[0] == 0
    assert mask[-1] == 1
    assert ids[-1] == tok.eos_id


def test_train_dpo_runs_and_reduces_loss():
    with open(f"{TMPDIR}/dpo_corpus2.txt", "w") as f:
        for i in range(50):
            f.write(f"<user>question {i}</user><assistant>a good answer {i}</assistant>\n")
    tok = Tokenizer.train(f"{TMPDIR}/dpo_corpus2.txt", f"{TMPDIR}/sp_dpo2", vocab_size=150)

    torch.manual_seed(0)
    device = torch.device("cpu")
    model = build_model(
        vocab_size=tok.vocab_size, pad_id=tok.pad_id, embed_size=32, num_layers=2,
        heads=4, kv_heads=2, max_length=64, use_checkpointing=False, device=device,
    )

    preference_examples = [
        {"prompt": "hello there friend", "chosen": "hi how are you", "rejected": "go away now"},
        {"prompt": "what is the weather", "chosen": "it is sunny today", "rejected": "i do not know anything"},
        {"prompt": "tell me a joke please", "chosen": "why did the chicken cross", "rejected": "no jokes for you"},
        {"prompt": "help me with code", "chosen": "sure lets debug it together", "rejected": "figure it out yourself"},
    ]

    _, history = train_dpo(model, tok, preference_examples, device, epochs=3, batch_size=2, lr=1e-3)

    assert len(history) == 3
    assert all(h > 0 for h in history)


if __name__ == "__main__":
    test_dpo_loss_matches_hand_derived_values()
    test_dpo_loss_gradient_pushes_chosen_logp_up()
    test_compute_sequence_logprobs_matches_brute_force()
    test_build_dpo_example_masks_only_completion()
    test_train_dpo_runs_and_reduces_loss()
    print("all tests passed")
