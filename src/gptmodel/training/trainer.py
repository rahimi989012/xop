import contextlib
import math
import os
import time

import torch
import torch.nn as nn
from tqdm.auto import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    class SummaryWriter:
        def __init__(self, log_dir=None):
            raise RuntimeError("tensorboard is not installed")


def build_optimizer_and_scheduler(
    model, lr=3e-4, weight_decay=0.01, warmup_steps=2000, t_max=100000,
    optimizer_offload=False, pinned=True,
):
    if optimizer_offload:
        from .zero import OffloadAdamW

        optimizer = OffloadAdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, pinned=pinned,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(t_max - warmup_steps, 1))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    return optimizer, scheduler


def resolve_amp(device):
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(device=device.type, enabled=(use_amp and not use_bf16))

    return use_amp, device.type, amp_dtype, scaler


def compute_loss(
    model, input_ids, labels, criterion, device_type, amp_dtype, use_amp,
    moe_aux_weight=0.0, position_ids=None, document_ids=None, return_outputs=False,
    use_chunked_ce=False, chunk_size=128, z_loss_weight=0.0, dft_weight=0.0,
):
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
        if use_chunked_ce and not return_outputs:
            from ..inference.kernels import fused_linear_cross_entropy
            res = model(input_ids, position_ids=position_ids, document_ids=document_ids, return_hidden_states=True)
            hidden = res[-1] if len(res) == 4 else res[0]
            ignore_idx = getattr(criterion, "ignore_index", -100)
            loss = fused_linear_cross_entropy(
                hidden, model.fc_out.weight, labels,
                bias=model.fc_out.bias, ignore_index=ignore_idx, chunk_size=chunk_size,
                z_loss_weight=z_loss_weight, dft_weight=dft_weight,
            )
            outputs = None
        else:
            outputs, _, _ = model(input_ids, position_ids=position_ids, document_ids=document_ids)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), labels.reshape(-1))

        if moe_aux_weight > 0:
            loss = loss + moe_aux_weight * model.moe_aux_loss()

    if return_outputs:
        return outputs, loss
    return loss


def _count_label_tokens(labels):
    return (labels != -100).sum().item()


def _gather_accuracy(outputs, labels, top_k=1):
    preds = outputs.argmax(dim=-1)
    correct = (preds == labels) & (labels != -100)
    total = (labels != -100).sum().item()
    return correct.sum().item(), total


def train_epoch(
    model, loader, optimizer, scheduler, scaler, criterion, device,
    device_type, amp_dtype, use_amp, accumulation_steps=1, moe_aux_weight=0.0,
    writer=None, global_step=0, clip_norm=1.0, packed=False,
    epoch=None, num_epochs=None, progress=True,
):
    model.train()

    metrics = {
        "loss": 0.0,
        "tokens": 0,
        "correct": 0,
        "label_tokens": 0,
        "moe_aux": 0.0,
        "grad_norm": 0.0,
        "batches": 0,
    }

    desc = f"Epoch {epoch + 1}/{num_epochs}" if epoch is not None else "train"
    pbar = tqdm(
        loader, desc=desc, leave=False, unit="batch",
        disable=not progress, mininterval=2.0, ncols=110,
    )

    epoch_start = time.time()

    for step, batch in enumerate(pbar):
        if packed:
            input_ids, labels, position_ids, document_ids = batch
            position_ids = position_ids.to(device)
            document_ids = document_ids.to(device)
        else:
            input_ids, labels = batch
            position_ids = None
            document_ids = None

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        outputs, loss = compute_loss(
            model, input_ids, labels, criterion, device_type, amp_dtype, use_amp,
            moe_aux_weight, position_ids, document_ids, return_outputs=True,
        )
        loss = loss / accumulation_steps

        scaler.scale(loss).backward()

        metrics["loss"] += loss.item() * accumulation_steps
        metrics["tokens"] += input_ids.numel()
        metrics["label_tokens"] += _count_label_tokens(labels)
        metrics["batches"] += 1

        with torch.no_grad():
            correct, _ = _gather_accuracy(outputs, labels)
            metrics["correct"] += correct

        is_last_batch = (step + 1 == len(loader))

        if (step + 1) % accumulation_steps == 0 or is_last_batch:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            global_step += 1

            metrics["grad_norm"] += float(grad_norm) if grad_norm is not None else 0.0

            if writer is not None:
                writer.add_scalar("train/loss", metrics["loss"] / (step + 1), global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        if progress:
            elapsed = time.time() - epoch_start
            tps = metrics["tokens"] / elapsed if elapsed > 0 else 0.0
            pbar.set_postfix(
                loss=f"{metrics['loss'] / (step + 1):.4f}",
                ppl=f"{math.exp(min(metrics['loss'] / (step + 1), 20)):.2f}",
                acc=f"{metrics['correct'] / max(metrics['label_tokens'], 1):.4f}",
                tok_s=f"{tps:,.0f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                refresh=False,
            )

    avg_loss = metrics["loss"] / max(metrics["batches"], 1)
    n_updates = max(metrics["batches"] // max(accumulation_steps, 1), 1)
    total_elapsed = time.time() - epoch_start
    epoch_metrics = {
        "loss": avg_loss,
        "perplexity": math.exp(min(avg_loss, 20)),
        "accuracy": metrics["correct"] / max(metrics["label_tokens"], 1),
        "tokens_per_sec": metrics["tokens"] / total_elapsed if total_elapsed > 0 else 0.0,
        "grad_norm": metrics["grad_norm"] / n_updates,
        "label_tokens": metrics["label_tokens"],
    }

    return epoch_metrics, global_step


@torch.no_grad()
def evaluate(model, loader, criterion, device, device_type, amp_dtype, use_amp, packed=False, progress=True):
    model.eval()

    total_loss = 0.0
    tokens = 0
    correct = 0
    label_tokens = 0
    batches = 0

    for batch in tqdm(
        loader, desc="val", leave=False, unit="batch",
        disable=not progress, mininterval=2.0, ncols=110,
    ):
        if packed:
            input_ids, labels, position_ids, document_ids = batch
            position_ids = position_ids.to(device)
            document_ids = document_ids.to(device)
        else:
            input_ids, labels = batch
            position_ids = None
            document_ids = None

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        outputs, loss = compute_loss(
            model, input_ids, labels, criterion, device_type, amp_dtype, use_amp,
            position_ids=position_ids, document_ids=document_ids,
            return_outputs=True,
        )

        total_loss += loss.item()
        tokens += input_ids.numel()
        label_tokens += _count_label_tokens(labels)
        correct += _gather_accuracy(outputs, labels)[0]
        batches += 1

    avg_loss = total_loss / max(batches, 1)
    return {
        "loss": avg_loss,
        "perplexity": math.exp(min(avg_loss, 20)),
        "accuracy": correct / max(label_tokens, 1),
        "label_tokens": label_tokens,
    }


def fit(
    model, train_loader, val_loader, device,
    num_epochs=15, accumulation_steps=16, patience=3,
    lr=3e-4, warmup_steps=2000, t_max=100000, moe_aux_weight=0.01,
    best_model_path="model_best.pt", last_checkpoint_path="model_last.pt",
    log_dir=None, resume=True, verbose=True, packed=False,
    optimizer_offload=False, pinned=True,
):
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, lr=lr, warmup_steps=warmup_steps, t_max=t_max,
        optimizer_offload=optimizer_offload, pinned=pinned,
    )
    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    writer = SummaryWriter(log_dir) if log_dir else None

    best_val_loss = float("inf")
    patience_counter = 0
    start_epoch = 0
    global_step = 0

    if resume and os.path.exists(last_checkpoint_path):
        ckpt = torch.load(last_checkpoint_path, map_location=device)

        rng_state = ckpt.get("rng_state")
        if rng_state is not None:
            if not isinstance(rng_state, torch.Tensor):
                rng_state = torch.tensor(rng_state, dtype=torch.uint8)
            with contextlib.suppress(Exception):
                torch.set_rng_state(rng_state.to(torch.uint8))

        cuda_rng_state = ckpt.get("cuda_rng_state")
        if torch.cuda.is_available() and cuda_rng_state is not None:
            with contextlib.suppress(Exception):
                torch.cuda.set_rng_state_all(cuda_rng_state)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])

        best_val_loss = ckpt["best_val_loss"]
        patience_counter = ckpt["patience_counter"]
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)

    history = []

    epoch_pbar = tqdm(
        range(start_epoch, num_epochs),
        desc="epochs",
        unit="epoch",
        initial=start_epoch,
        total=num_epochs,
        disable=not verbose,
    )

    for epoch in epoch_pbar:
        epoch_start = time.time()

        train_metrics, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, device,
            device_type, amp_dtype, use_amp, accumulation_steps, moe_aux_weight,
            writer, global_step, packed=packed,
            epoch=epoch, num_epochs=num_epochs, progress=verbose,
        )

        val_metrics = evaluate(
            model, val_loader, criterion, device, device_type, amp_dtype, use_amp,
            packed=packed, progress=verbose,
        )

        val_loss = val_metrics["loss"]

        epoch_time = time.time() - epoch_start
        lr_now = optimizer.param_groups[0]["lr"]

        if writer is not None:
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/perplexity", val_metrics["perplexity"], epoch)
            writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)
            writer.add_scalar("train/perplexity", train_metrics["perplexity"], epoch)
            writer.add_scalar("train/accuracy", train_metrics["accuracy"], epoch)
            writer.add_scalar("train/tokens_per_sec", train_metrics["tokens_per_sec"], epoch)
            writer.add_scalar("train/grad_norm", train_metrics["grad_norm"], epoch)
            writer.add_scalar("train/epoch_time", epoch_time, epoch)

        epoch_pbar.set_postfix(
            train_loss=f"{train_metrics['loss']:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_ppl=f"{val_metrics['perplexity']:.2f}",
            val_acc=f"{val_metrics['accuracy']:.4f}",
        )

        if verbose:
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Train Loss {train_metrics['loss']:.4f} (ppl {train_metrics['perplexity']:.2f}) | "
                f"Val Loss {val_loss:.4f} (ppl {val_metrics['perplexity']:.2f}, acc {val_metrics['accuracy']:.4f}) | "
                f"LR {lr_now:.2e} | grad_norm {train_metrics['grad_norm']:.2f} | "
                f"{train_metrics['tokens_per_sec']:,.0f} tok/s | {epoch_time:.1f}s"
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_loss,
            "train_perplexity": train_metrics["perplexity"],
            "val_perplexity": val_metrics["perplexity"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "tokens_per_sec": train_metrics["tokens_per_sec"],
            "grad_norm": train_metrics["grad_norm"],
            "lr": lr_now,
            "epoch_time": epoch_time,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
        else:
            patience_counter += 1

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "global_step": global_step,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, last_checkpoint_path)

        if patience_counter >= patience:
            if verbose:
                print("Early stopping")
            break

    return history
