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
from gptmodel.generation import generate
from gptmodel.model import build_model
from gptmodel.tokenizer import Tokenizer


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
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

    avg_loss = total_loss / max(batches, 1)
    ppl = math.exp(min(avg_loss, 20))
    acc = total_correct / max(label_tokens, 1)
    return avg_loss, ppl, acc


def run_training():
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    tok_path = "data/tokenizer_20k.model"
    dataset_name = "25k" if Path("data/train_25k.jsonl").exists() else "20k"
    train_path = f"data/train_{dataset_name}.jsonl"
    val_path = f"data/val_{dataset_name}.jsonl"

    tokenizer = Tokenizer.load(tok_path)
    print(f"Loaded tokenizer with vocab size {tokenizer.vocab_size}", flush=True)

    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path)
    print(f"Loaded {len(train_data)} train samples and {len(val_data)} val samples", flush=True)

    max_seq_len = 512
    t0 = time.time()
    train_dataset = TextDataset(train_data, tokenizer, max_seq_len=max_seq_len)
    val_dataset = TextDataset(val_data, tokenizer, max_seq_len=max_seq_len)
    print(f"Tokenized datasets in {time.time() - t0:.2f}s", flush=True)

    batch_size = 4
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

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "embed_size": 384,
        "num_layers": 8,
        "heads": 6,
        "kv_heads": 2,
        "attention_type": "mla",
        "qk_clip": 10.0,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0,
        "max_length": max_seq_len,
    }

    with open(checkpoint_dir / f"agent_coder_{dataset_name}_config.json", "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)

    model = build_model(**model_config, device=device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model initialized: {param_count:,} parameters", flush=True)

    lr = 3e-4
    accumulation_steps = 8
    num_epochs = 1
    total_batches = len(train_loader)
    total_optimizer_steps = (total_batches * num_epochs) // accumulation_steps
    warmup_steps = min(100, total_optimizer_steps // 10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_optimizer_steps - warmup_steps, 1))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    scaler = torch.amp.GradScaler(device="cuda", enabled=False)

    best_val_loss = float("inf")
    best_model_path = str(checkpoint_dir / f"agent_coder_{dataset_name}_best.pt")

    print(f"Starting training: {num_epochs} epoch, {total_batches} batches, effective batch size {batch_size * accumulation_steps}", flush=True)

    global_step = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_tokens = 0
        epoch_start = time.time()

        for step, batch in enumerate(train_loader):
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs, _, _ = model(inputs)
                loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
                loss_scaled = loss / accumulation_steps

            scaler.scale(loss_scaled).backward()

            running_loss += loss.item()
            running_tokens += inputs.numel()

            if (step + 1) % accumulation_steps == 0 or (step + 1) == total_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            if (step + 1) % 200 == 0 or (step + 1) == total_batches:
                elapsed = time.time() - epoch_start
                avg_loss = running_loss / (step + 1)
                ppl = math.exp(min(avg_loss, 20))
                tok_s = running_tokens / max(elapsed, 0.001)
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch+1} [{step+1}/{total_batches}] | "
                    f"Loss: {avg_loss:.4f} | PPL: {ppl:.2f} | "
                    f"LR: {cur_lr:.2e} | {tok_s:,.0f} tok/s | Elapsed: {elapsed:.1f}s",
                    flush=True,
                )

        val_loss, val_ppl, val_acc = evaluate(model, val_loader, criterion, device)
        total_time = time.time() - start_time
        print(
            f"\n--- Epoch {epoch+1} Complete ---\n"
            f"Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} | Val Acc: {val_acc:.4f} | "
            f"Total Time: {total_time:.1f}s",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model checkpoint to {best_model_path}", flush=True)

    print("\n=== Model Generation Tests ===", flush=True)
    model.eval()
    test_prompts = [
        "<user>\nWrite a Python function to check if a number is prime.\n</user>\n<assistant>\n",
        "<user>\nCheck if file `myagent/agent.py` exists in the repository.\n</user>\n<assistant>\n<think>\n",
    ]

    for p in test_prompts:
        prompt_ids = torch.tensor(
            [[tokenizer.sos_id] + tokenizer.encode(p, add_sos_eos=False)],
            dtype=torch.long,
            device=device,
        )
        gen = generate(
            model=model,
            tokenizer=tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=100,
            temperature=0.7,
            top_p=0.9,
        )
        decoded = tokenizer.decode(gen)
        print(f"\n[Prompt]:\n{p.strip()}\n[Generated]:\n{decoded}\n" + "-" * 50, flush=True)


if __name__ == "__main__":
    run_training()
