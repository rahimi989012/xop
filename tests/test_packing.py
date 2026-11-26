import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from gptmodel.model import build_model
from gptmodel.packing import PackedDataset, pack_sequences, packed_collate_fn, packing_stats


def test_pack_sequences_structure():
    examples = [
        (torch.tensor([1, 2, 3]), torch.tensor([2, 3, 4])),
        (torch.tensor([5, 6]), torch.tensor([6, 7])),
        (torch.tensor([8, 9, 10, 11]), torch.tensor([9, 10, 11, 12])),
    ]
    packs = pack_sequences(examples, max_seq_len=6, pad_id=0)

    ids0, labels0, pos0, doc0 = packs[0]
    assert ids0.tolist() == [1, 2, 3, 5, 6, 0]
    assert labels0.tolist() == [2, 3, 4, 6, 7, -100]
    assert pos0.tolist() == [0, 1, 2, 0, 1, 0]
    assert doc0.tolist() == [0, 0, 0, 1, 1, -1]

    ids1, labels1, pos1, doc1 = packs[1]
    assert ids1[:4].tolist() == [8, 9, 10, 11]
    assert doc1[:4].tolist() == [0, 0, 0, 0]


def test_oversized_example_gets_truncated_not_dropped():
    examples = [(torch.arange(10), torch.arange(10))]
    packs = pack_sequences(examples, max_seq_len=4, pad_id=0)
    assert len(packs) == 1
    assert packs[0][0].tolist() == [0, 1, 2, 3]


def test_packing_improves_utilization():
    examples = [
        (torch.arange(i % 5 + 1), torch.arange(i % 5 + 1))
        for i in range(20)
    ]
    stats = packing_stats(examples, max_seq_len=16)
    assert stats["packed_utilization"] > stats["unpacked_utilization"]
    assert stats["real_tokens"] == sum(len(ids) for ids, _ in examples)


def test_packed_attention_blocks_cross_document_leakage():
    torch.manual_seed(0)
    model = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=32, use_checkpointing=False)
    model.eval()

    input_ids = torch.tensor([[5, 6, 7, 20, 21, 22, 0, 0]])
    document_ids = torch.tensor([[0, 0, 0, 1, 1, 1, -1, -1]])
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 0]])

    with torch.no_grad():
        out_a, _, _ = model(input_ids, position_ids=position_ids, document_ids=document_ids)

    perturbed = input_ids.clone()
    perturbed[0, 1] = 8

    with torch.no_grad():
        out_b, _, _ = model(perturbed, position_ids=position_ids, document_ids=document_ids)

    assert not torch.allclose(out_a[0, 1], out_b[0, 1])
    assert not torch.allclose(out_a[0, 2], out_b[0, 2])
    assert torch.allclose(out_a[0, 3], out_b[0, 3]), "changing a token in document 0 leaked into document 1"
    assert torch.allclose(out_a[0, 4], out_b[0, 4])
    assert torch.allclose(out_a[0, 5], out_b[0, 5])


def test_packed_document_matches_standalone_processing_exactly():
    torch.manual_seed(1)
    model = build_model(vocab_size=50, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=32, use_checkpointing=False)
    model.eval()

    doc_a = torch.tensor([5, 6, 7, 8])
    doc_b = torch.tensor([20, 21, 22])

    alone_input = torch.cat([doc_a, torch.zeros(4, dtype=torch.long)]).unsqueeze(0)
    with torch.no_grad():
        alone_out, _, _ = model(alone_input)

    packed_input = torch.cat([doc_a, doc_b, torch.zeros(1, dtype=torch.long)]).unsqueeze(0)
    packed_doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, -1]])
    packed_pos_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 0]])
    with torch.no_grad():
        packed_out, _, _ = model(packed_input, position_ids=packed_pos_ids, document_ids=packed_doc_ids)

    assert torch.allclose(alone_out[0, :4], packed_out[0, :4], atol=1e-5), \
        "packing document A with document B changed A's own output - masking or position handling is wrong"


def test_packed_collate_and_train_epoch_integration():
    import torch.nn as nn
    from gptmodel.train import build_optimizer_and_scheduler, resolve_amp, train_epoch
    from torch.utils.data import DataLoader

    torch.manual_seed(0)
    vocab_size = 20
    examples = []
    for i in range(20):
        length = (i % 4) + 2
        ids = torch.randint(1, vocab_size, (length,))
        labels = torch.cat([ids[1:], torch.tensor([-100])])
        examples.append((ids, labels))

    dataset = PackedDataset(examples, max_seq_len=16, pad_id=0)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=packed_collate_fn)

    device = torch.device("cpu")
    model = build_model(vocab_size=vocab_size, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=16, use_checkpointing=False, device=device)

    optimizer, scheduler = build_optimizer_and_scheduler(model, lr=1e-2, warmup_steps=2, t_max=200)
    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    losses = []
    for _ in range(15):
        train_metrics, _ = train_epoch(
            model, loader, optimizer, scheduler, scaler, criterion, device,
            device_type, amp_dtype, use_amp, packed=True,
        )
        losses.append(train_metrics["loss"])

    assert losses[-1] < losses[0], f"packed training didn't reduce loss: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_fit_with_packed_data_trains_end_to_end():
    import shutil
    import tempfile

    from gptmodel.train import fit

    tmp = Path(tempfile.mkdtemp())
    try:
        torch.manual_seed(0)
        vocab_size = 20
        examples = []
        for i in range(24):
            length = (i % 4) + 2
            ids = torch.randint(1, vocab_size, (length,))
            labels = torch.cat([ids[1:], torch.tensor([-100])])
            examples.append((ids, labels))

        dataset = PackedDataset(examples, max_seq_len=16, pad_id=0)
        from torch.utils.data import DataLoader
        loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=packed_collate_fn)

        device = torch.device("cpu")
        model = build_model(vocab_size=vocab_size, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2, max_length=16, use_checkpointing=False, device=device)

        history = fit(
            model, loader, loader, device, num_epochs=15, accumulation_steps=1, patience=99,
            lr=1e-2, warmup_steps=2, t_max=200, moe_aux_weight=0.0,
            best_model_path=str(tmp / "best.pt"), last_checkpoint_path=str(tmp / "last.pt"),
            resume=False, verbose=False, packed=True,
        )
        assert history[-1]["train_loss"] < history[0]["train_loss"]
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_pack_sequences_structure()
    test_oversized_example_gets_truncated_not_dropped()
    test_packing_improves_utilization()
    test_packed_attention_blocks_cross_document_leakage()
    test_packed_document_matches_standalone_processing_exactly()
    test_packed_collate_and_train_epoch_integration()
    test_fit_with_packed_data_trains_end_to_end()
    print("all tests passed")
