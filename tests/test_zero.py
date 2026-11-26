import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from gptmodel.model import build_model
from gptmodel.zero import OffloadAdamW

CUDA = torch.cuda.is_available()


def test_matches_adamw_exactly_on_cpu():
    torch.manual_seed(0)
    w_ref = torch.nn.Parameter(torch.randn(50, 50))
    w_off = torch.nn.Parameter(w_ref.data.clone())

    opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, weight_decay=0.01)
    opt_off = OffloadAdamW([w_off], lr=1e-2, weight_decay=0.01, pinned=False)

    for _ in range(30):
        g = torch.randn_like(w_ref)
        w_ref.grad = g.clone()
        w_off.grad = g.clone()
        opt_ref.step()
        opt_off.step()
        opt_ref.zero_grad()
        opt_off.zero_grad()

    diff = (w_ref.data - w_off.data).abs().max().item()
    assert diff < 1e-5


def test_scheduler_compat_and_state_round_trip():
    w = torch.nn.Parameter(torch.randn(20, 20))
    opt = OffloadAdamW([w], lr=1e-2, pinned=False)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=5)

    for _ in range(5):
        w.grad = torch.randn_like(w)
        opt.step()
        sched.step()

    sd = opt.state_dict()

    w2 = torch.nn.Parameter(torch.randn(20, 20))
    opt2 = OffloadAdamW([w2], lr=1e-3, pinned=False)
    opt2.load_state_dict(sd)

    w.grad = torch.randn_like(w)
    w2.grad = w.grad.clone()
    opt.step()
    opt2.step()
    assert torch.allclose(w.data, w2.data, atol=1e-7)
    assert opt2.param_groups[0]["lr"] == sd["param_groups"][0]["lr"]


def test_state_survives_real_save_load():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    d = tempfile.mkdtemp()
    torch.manual_seed(0)
    m = build_model(
        vocab_size=100, pad_id=0, embed_size=64, num_layers=2, heads=4,
        kv_heads=2, max_length=64, use_checkpointing=False,
        dropout=0.0, device="cuda",
    )
    opt = OffloadAdamW(m.parameters(), lr=1e-2, pinned=True)

    x = torch.randint(1, 100, (16, 32), device="cuda")
    y = torch.randint(1, 100, (16, 32), device="cuda")
    crit = torch.nn.CrossEntropyLoss(ignore_index=-100)

    out, _, _ = m(x)
    loss = crit(out.reshape(-1, 100), y.reshape(-1))
    loss.backward()
    opt.step()
    opt.zero_grad()

    out, _, _ = m(x)
    loss = crit(out.reshape(-1, 100), y.reshape(-1))
    loss.backward()
    grads = {n: (p.grad.detach().clone() if p.grad is not None else None)
             for n, p in m.named_parameters()}

    ckpt = {"model": m.state_dict(), "opt": opt.state_dict()}
    torch.save(ckpt, f"{d}/c.pt")

    opt.step()
    w_direct = {n: p.data.clone() for n, p in m.named_parameters()}

    torch.manual_seed(0)
    m2 = build_model(
        vocab_size=100, pad_id=0, embed_size=64, num_layers=2, heads=4,
        kv_heads=2, max_length=64, use_checkpointing=False,
        dropout=0.0, device="cuda",
    )
    opt2 = OffloadAdamW(m2.parameters(), lr=1e-2, pinned=True)
    loaded = torch.load(f"{d}/c.pt", map_location="cuda")
    m2.load_state_dict(loaded["model"])
    opt2.load_state_dict(loaded["opt"])

    for n, p in m2.named_parameters():
        p.grad = grads[n].clone() if grads[n] is not None else None
    opt2.step()

    for n, p in m2.named_parameters():
        if grads[n] is not None:
            assert torch.equal(w_direct[n], p.data), f"param {n} diverged after resume"


def test_offload_optimizer_saves_vram_on_gpu():
    if not CUDA:
        print("skipped: no CUDA device")
        return

    device = torch.device("cuda")

    def peak_with(offload):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = build_model(
            vocab_size=32000, pad_id=0, embed_size=512, num_layers=8,
            heads=8, kv_heads=4, max_length=256,
            use_checkpointing=True, dropout=0.0, device=device,
        )
        if offload:
            opt = OffloadAdamW(m.parameters(), lr=1e-4, pinned=True)
        else:
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        x = torch.randint(1, 32000, (2, 128), device=device)
        y = torch.randint(1, 32000, (2, 128), device=device)
        out, _, _ = m(x)
        loss = torch.nn.functional.cross_entropy(
            out.reshape(-1, 32000), y.reshape(-1), ignore_index=-100
        )
        loss.backward()
        opt.step()
        peak = torch.cuda.max_memory_allocated()
        del m, opt
        torch.cuda.empty_cache()
        return peak

    peak_std = peak_with(False)
    peak_off = peak_with(True)
    assert peak_off < peak_std * 0.6, (
        f"offload peak {peak_off/1e9:.2f}GB not sufficiently below "
        f"standard {peak_std/1e9:.2f}GB"
    )


def test_fit_accepts_optimizer_offload():
    from gptmodel.train import fit

    device = torch.device("cuda" if CUDA else "cpu")
    d = tempfile.mkdtemp()

    torch.manual_seed(0)
    m = build_model(
        vocab_size=100, pad_id=0, embed_size=64, num_layers=2, heads=4,
        kv_heads=2, max_length=64, use_checkpointing=False,
        dropout=0.0, device=device,
    )
    loader = [(torch.randint(1, 100, (8, 16)), torch.randint(1, 100, (8, 16)))]
    h = fit(
        m, loader, loader, device, num_epochs=2, accumulation_steps=2,
        lr=1e-2, warmup_steps=1, t_max=20, moe_aux_weight=0.0,
        best_model_path=f"{d}/b.pt", last_checkpoint_path=f"{d}/l.pt",
        resume=False, verbose=False, optimizer_offload=True,
    )
    assert len(h) == 2
    assert all(e["train_loss"] > 0 for e in h)


if __name__ == "__main__":
    test_matches_adamw_exactly_on_cpu()
    test_scheduler_compat_and_state_round_trip()
    test_state_survives_real_save_load()
    test_offload_optimizer_saves_vram_on_gpu()
    test_fit_accepts_optimizer_offload()
    print("all tests passed")
