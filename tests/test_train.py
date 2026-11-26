import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn as nn
from gptmodel.model import build_model
from gptmodel.train import (
    build_optimizer_and_scheduler,
    evaluate,
    resolve_amp,
    train_epoch,
)
from torch.utils.data import DataLoader, TensorDataset


def _make_toy_loader(vocab_size=20, seq_len=8, n_samples=16, batch_size=8):
    torch.manual_seed(0)
    x = torch.randint(1, vocab_size, (n_samples, seq_len))
    y = x.clone()
    y[:, :-1] = x[:, 1:]
    y[:, -1] = -100
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)


def test_train_epoch_actually_reduces_loss():
    torch.manual_seed(0)
    device = torch.device("cpu")
    loader = _make_toy_loader()

    model = build_model(
        vocab_size=20, pad_id=0, embed_size=32, num_layers=2, heads=4,
        kv_heads=2, max_length=16, use_checkpointing=False, device=device,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(model, lr=1e-2, warmup_steps=5, t_max=500)
    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    losses = []
    start = time.time()
    for _ in range(40):
        train_metrics, _ = train_epoch(
            model, loader, optimizer, scheduler, scaler, criterion, device,
            device_type, amp_dtype, use_amp, accumulation_steps=1,
        )
        losses.append(train_metrics["loss"])
    duration = time.time() - start

    assert losses[-1] < losses[0] * 0.3, f"loss barely moved: {losses[0]:.3f} -> {losses[-1]:.3f}"
    assert duration < 30, f"toy training took too long: {duration:.1f}s"


def test_evaluate_metrics_are_consistent():
    torch.manual_seed(0)
    device = torch.device("cpu")
    loader = _make_toy_loader()

    model = build_model(
        vocab_size=20, pad_id=0, embed_size=32, num_layers=2, heads=4,
        kv_heads=2, max_length=16, use_checkpointing=False, device=device,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(model, lr=1e-2, warmup_steps=5, t_max=500)
    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    for _ in range(40):
        train_epoch(
            model, loader, optimizer, scheduler, scaler, criterion, device,
            device_type, amp_dtype, use_amp, progress=False,
        )

    val_metrics = evaluate(model, loader, criterion, device, device_type, amp_dtype, use_amp, progress=False)

    assert val_metrics["loss"] < 0.5
    assert val_metrics["accuracy"] > 0.8, "near-zero loss must imply high accuracy"
    assert val_metrics["perplexity"] < 1.7


def test_evaluate_matches_train_epoch_loss_scale():
    torch.manual_seed(0)
    device = torch.device("cpu")
    loader = _make_toy_loader()

    model = build_model(
        vocab_size=20, pad_id=0, embed_size=32, num_layers=2, heads=4,
        kv_heads=2, max_length=16, use_checkpointing=False, device=device,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(model, lr=1e-2, warmup_steps=5, t_max=500)
    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    for _ in range(10):
        train_epoch(model, loader, optimizer, scheduler, scaler, criterion, device, device_type, amp_dtype, use_amp)

    val_metrics = evaluate(model, loader, criterion, device, device_type, amp_dtype, use_amp)
    val_loss = val_metrics["loss"]
    assert val_loss > 0
    assert val_loss < 3.5

    assert 0.0 <= val_metrics["accuracy"] <= 1.0
    assert val_metrics["perplexity"] > 1.0


def test_moe_model_also_trains():
    torch.manual_seed(0)
    device = torch.device("cpu")
    loader = _make_toy_loader()

    model = build_model(
        vocab_size=20, pad_id=0, embed_size=32, num_layers=2, heads=4, kv_heads=2,
        max_length=16, use_checkpointing=False, use_moe=True, num_experts=4, moe_top_k=2, device=device,
    )

    optimizer, scheduler = build_optimizer_and_scheduler(model, lr=1e-2, warmup_steps=5, t_max=500)
    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    losses = []
    for _ in range(25):
        train_metrics, _ = train_epoch(
            model, loader, optimizer, scheduler, scaler, criterion, device,
            device_type, amp_dtype, use_amp, moe_aux_weight=0.01,
        )
        losses.append(train_metrics["loss"])

    assert losses[-1] < losses[0] * 0.6, f"MoE model didn't learn: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_resume_reproduces_training_trajectory():
    import tempfile
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        from gptmodel.train import fit

        def build_for_run():
            loader = _make_toy_loader()
            torch.manual_seed(0)
            model = build_model(
                vocab_size=20, pad_id=0, embed_size=16, num_layers=1, heads=2,
                kv_heads=1, max_length=16, use_checkpointing=False, device=torch.device("cpu"),
            )
            return loader, model

        device = torch.device("cpu")

        loader_a, model_a = build_for_run()
        history_a = fit(
            model_a, loader_a, loader_a, device, num_epochs=3, accumulation_steps=1, patience=99,
            lr=1e-2, warmup_steps=2, t_max=100, moe_aux_weight=0.0,
            best_model_path=str(tmp_dir / "best.pt"), last_checkpoint_path=str(tmp_dir / "last.pt"),
            resume=False, verbose=False,
        )

        loader_b, model_b = build_for_run()
        history_b_part1 = fit(
            model_b, loader_b, loader_b, device, num_epochs=2, accumulation_steps=1, patience=99,
            lr=1e-2, warmup_steps=2, t_max=100, moe_aux_weight=0.0,
            best_model_path=str(tmp_dir / "best2.pt"), last_checkpoint_path=str(tmp_dir / "last2.pt"),
            resume=False, verbose=False,
        )
        history_b_part2 = fit(
            model_b, loader_b, loader_b, device, num_epochs=3, accumulation_steps=1, patience=99,
            lr=1e-2, warmup_steps=2, t_max=100, moe_aux_weight=0.0,
            best_model_path=str(tmp_dir / "best2.pt"), last_checkpoint_path=str(tmp_dir / "last2.pt"),
            resume=True, verbose=False,
        )

        assert len(history_a) == 3
        assert len(history_b_part1) == 2
        assert len(history_b_part2) == 1
        assert abs(history_a[2]["train_loss"] - history_b_part2[0]["train_loss"]) < 1e-4
        assert abs(history_a[0]["train_loss"] - history_b_part1[0]["train_loss"]) < 1e-4
    finally:
        import shutil
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    test_evaluate_metrics_are_consistent()
    test_train_epoch_actually_reduces_loss()
    test_evaluate_matches_train_epoch_loss_scale()
    test_moe_model_also_trains()
    test_resume_reproduces_training_trajectory()
    print("all tests passed")
