import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.sampling import (
    apply_no_repeat_ngram,
    apply_repetition_penalty,
    apply_sampling,
    has_repeat_cycle,
    min_p_filtering,
    top_k_filtering,
    top_p_filtering,
)


def test_top_k_filtering_keeps_exactly_k():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    filtered = top_k_filtering(logits, top_k=2)
    kept = (filtered[0] != float("-inf")).sum().item()
    assert kept == 2
    assert filtered[0, 0] == 5.0
    assert filtered[0, 1] == 4.0


def test_top_k_filtering_none_is_noop():
    logits = torch.tensor([[5.0, 4.0, 3.0]])
    assert torch.equal(top_k_filtering(logits, None), logits)


def test_top_p_filtering_keeps_smallest_set_exceeding_threshold():
    logits = torch.log(torch.tensor([[0.5, 0.35, 0.1, 0.05]]))
    filtered = top_p_filtering(logits, top_p=0.8)
    kept = (filtered[0] != float("-inf"))
    assert kept.tolist() == [True, True, False, False]


def test_min_p_filtering_matches_definition():
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.5, -3.0]])
    probs = torch.softmax(logits, dim=-1)
    filtered = min_p_filtering(logits, min_p=0.2)
    kept = filtered[0] != float("-inf")
    expected = probs[0] >= 0.2 * probs[0].max()
    assert torch.equal(kept, expected)
    assert kept.sum().item() < 5


def test_repetition_penalty_reduces_repeated_positive_logit():
    logits = torch.tensor([[2.0, 2.0, 2.0]])
    generated = torch.tensor([[0]])
    penalized = apply_repetition_penalty(logits, generated, penalty=1.5)
    assert penalized[0, 0] < logits[0, 0]
    assert penalized[0, 1] == logits[0, 1]


def test_repetition_penalty_noop_at_1():
    logits = torch.tensor([[2.0, -1.0, 0.5]])
    generated = torch.tensor([[0, 1]])
    assert torch.equal(apply_repetition_penalty(logits, generated, penalty=1.0), logits)


def test_apply_sampling_temperature_zero_is_greedy():
    logits = torch.tensor([[1.0, 5.0, 2.0]])
    token = apply_sampling(logits, temperature=0)
    assert token.item() == 1


def test_apply_sampling_min_p_wired_through():
    torch.manual_seed(0)
    logits = torch.tensor([[10.0, -10.0, -10.0, -10.0]])
    for _ in range(20):
        token = apply_sampling(logits, temperature=1.0, min_p=0.5)
        assert token.item() == 0


def test_no_repeat_ngram_and_repeat_cycle_guard():
    logits = torch.tensor([[1.0, 9.0, 2.0, 3.0]])
    seq = [5, 6, 7, 1, 8, 5, 6, 7]
    masked = apply_no_repeat_ngram(logits, seq, ngram_size=4)
    assert masked[0, 1].item() == float("-inf")
    assert masked[0, 2].item() == 2.0

    assert has_repeat_cycle([1, 2, 3, 2, 3, 2, 3], min_period=2, max_period=8, min_repeats=3) == 2
    assert has_repeat_cycle([1, 2, 3, 4, 5, 6], min_period=2, max_period=8, min_repeats=3) == 0


if __name__ == "__main__":
    test_top_k_filtering_keeps_exactly_k()
    test_top_k_filtering_none_is_noop()
    test_top_p_filtering_keeps_smallest_set_exceeding_threshold()
    test_min_p_filtering_matches_definition()
    test_repetition_penalty_reduces_repeated_positive_logit()
    test_repetition_penalty_noop_at_1()
    test_apply_sampling_temperature_zero_is_greedy()
    test_apply_sampling_min_p_wired_through()
    test_no_repeat_ngram_and_repeat_cycle_guard()
    print("all tests passed")
