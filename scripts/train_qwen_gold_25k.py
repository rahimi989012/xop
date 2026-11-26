import functools
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gptmodel.data import BucketBatchSampler, TextDataset, collate_fn
from gptmodel.model import build_model
from gptmodel.tokenizer import QwenTokenizer
from gptmodel.zero import OffloadAdamW


def load_jsonl(path, limit=None):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
                if limit and len(data) >= limit:
                    break
    return data


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    label_tokens = 0
    batches = 0

    with torch.no_grad():
        for batch in loader:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs, _, _ = model(inputs)
                loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))

            total_loss += loss.item()
            preds = outputs.argmax(dim=-1)
            valid = (labels != -100)
            correct = (preds == labels) & valid
            total_correct += correct.sum().item()
            label_tokens += valid.sum().item()
            total_tokens += inputs.numel()
            batches += 1
            if batches >= 50:
                break

    avg_loss = total_loss / max(batches, 1)
    ppl = math.exp(min(avg_loss, 20))
    acc = total_correct / max(label_tokens, 1)
    return avg_loss, ppl, acc


def run_training():
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    tok_dir = "checkpoints/qwen2.5_coder_1.5b"
    train_path = "data/train_gold_25k.jsonl"
    val_path = "data/val_gold_25k.jsonl"

    tokenizer = QwenTokenizer.load(tok_dir)
    print(f"Loaded tokenizer with vocab size {tokenizer.vocab_size}", flush=True)

    print("Loading training and validation datasets...", flush=True)
    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path, limit=500)
    print(f"Loaded {len(train_data)} train samples and {len(val_data)} val samples", flush=True)

    max_seq_len = 384
    t0 = time.time()
    train_dataset = TextDataset(train_data, tokenizer, max_seq_len=max_seq_len)
    val_dataset = TextDataset(val_data, tokenizer, max_seq_len=max_seq_len)
    print(f"Tokenized datasets in {time.time() - t0:.2f}s", flush=True)

    batch_size = 2
    grad_accum_steps = 4
    collate = functools.partial(collate_fn, pad_id=tokenizer.pad_id)

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=BucketBatchSampler(train_dataset.lengths, batch_size=batch_size, bucket_size=100, shuffle=True),
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=BucketBatchSampler(val_dataset.lengths, batch_size=batch_size, bucket_size=100, shuffle=False),
        collate_fn=collate,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    donor_ckpt = "checkpoints/qwen2.5_coder_1.5b_transplanted.pt"
    print(f"Loading transplanted donor weights from {donor_ckpt}...", flush=True)
    ckpt = torch.load(donor_ckpt, map_location="cpu")
    state_dict = ckpt.pop("model_state_dict")
    ckpt["use_checkpointing"] = True

    model = build_model(**ckpt, device=device)
    model.load_state_dict(state_dict)
    model.bfloat16()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}", flush=True)

    lr = 1.5e-5
    optimizer = OffloadAdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    val_loss, val_ppl, val_acc = evaluate(model, val_loader, criterion, device)
    print(f"Initial Donor Validation - Loss: {val_loss:.4f}, PPL: {val_ppl:.2f}, Accuracy: {val_acc*100:.2f}%", flush=True)

    max_steps = 300
    eval_every = 50
    step = 0
    running_loss = 0.0
    accum_count = 0
    t_start = time.time()
    best_loss = val_loss

    model.train()
    optimizer.zero_grad()

    print(f"Starting fine-tuning on Gold 25K mixture for {max_steps} steps (effective batch size = {batch_size * grad_accum_steps})...", flush=True)

    for epoch in range(1):
        for batch in train_loader:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs, _, _ = model(inputs)
                loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
                loss = loss / grad_accum_steps

            loss.backward()
            running_loss += loss.item() * grad_accum_steps
            accum_count += 1

            if accum_count % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                step += 1

                if step % 10 == 0:
                    elapsed = time.time() - t_start
                    tok_per_sec = (step * batch_size * grad_accum_steps * inputs.size(1)) / max(elapsed, 1)
                    print(f"Step {step}/{max_steps} | Loss: {running_loss / 10:.4f} | Speed: {tok_per_sec:.1f} tok/s | Elapsed: {elapsed:.1f}s", flush=True)
                    running_loss = 0.0

                if step % eval_every == 0 or step == max_steps:
                    val_loss, val_ppl, val_acc = evaluate(model, val_loader, criterion, device)
                    print(f"--> [Eval @ Step {step}] Val Loss: {val_loss:.4f} | PPL: {val_ppl:.2f} | Acc: {val_acc*100:.2f}%", flush=True)

                    if val_loss < best_loss or step == max_steps:
                        best_loss = min(best_loss, val_loss)
                        best_path = checkpoint_dir / "qwen2.5_coder_gold25k_best.pt"
                        cfg_path = checkpoint_dir / "qwen2.5_coder_gold25k_config.json"
                        print(f"Saving checkpoint to {best_path}...", flush=True)
                        save_dict = {
                            **ckpt,
                            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        }
                        torch.save(save_dict, str(best_path))
                        with open(cfg_path, "w", encoding="utf-8") as f:
                            json.dump(ckpt, f, indent=2)

                    model.train()

                if step >= max_steps:
                    break
        if step >= max_steps:
            break

    total_time = time.time() - t_start
    print(f"Fine-tuning complete in {total_time:.2f}s! Best Val Loss: {best_loss:.4f}", flush=True)


if __name__ == "__main__":
    run_training()
