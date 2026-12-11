import argparse
import functools
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from gptmodel.core.checkpoint import (
    load_gpt_model,
    load_gpt_model_safetensors,
    model_config_dict,
    save_model_safetensors,
)
from gptmodel.tokenization.tokenizer import QwenTokenizer
from gptmodel.training.data import BucketBatchSampler, TextDataset, collate_fn
from gptmodel.training.packing import PackedDataset, packed_collate_fn, packing_stats
from gptmodel.training.trainer import compute_loss, resolve_amp

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)


def _unwrap_model(model):
    return getattr(model, "_orig_mod", model)


def _load_jsonl(path, max_samples=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def _copy_tokenizer_files(src_dir, dst_dir):
    src = Path(src_dir)
    if src.is_file():
        src = src.parent
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for name in _TOKENIZER_FILES:
        cand = src / name
        if cand.exists() and cand.resolve() != (dst / name).resolve():
            shutil.copy2(str(cand), str(dst / name))


def _load_model_any(path, device):
    p = Path(path)
    if p.is_dir():
        st = p / "model.safetensors"
        if st.exists():
            return load_gpt_model_safetensors(str(st), device)
        pts = sorted(p.glob("*.pt"))
        if pts:
            return load_gpt_model(str(pts[0]), device)
        raise FileNotFoundError(f"No model.safetensors or .pt checkpoint in {p}")
    if p.suffix == ".safetensors":
        return load_gpt_model_safetensors(str(p), device)
    return load_gpt_model(str(p), device)


def _build_param_groups(model, weight_decay):
    decay = []
    no_decay = []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def select_optimizer_mode(total_params, vram_gb, is_cuda):
    if not is_cuda:
        return "adamw"
    param_gb = (total_params * 2.0) / (1024 ** 3)
    if vram_gb >= max(55.0, param_gb * 6.0 + 6.0) or total_params < 1_800_000_000:
        return "fused"
    if vram_gb >= max(32.0, param_gb * 3.4 + 6.0):
        return "adamw8bit"
    if vram_gb >= max(18.0, param_gb * 2.1 + 3.0):
        return "paged_adamw8bit"
    return "offload"


def should_enable_compile(compile_requested, total_params, vram_gb, is_cuda, platform_name=None):
    if not compile_requested or not is_cuda:
        return False
    plat = sys.platform if platform_name is None else platform_name
    if plat == "win32":
        return False
    param_gb = (total_params * 2.0) / (1024 ** 3)
    return vram_gb >= max(32.0, param_gb * 3.5 + 6.0) or total_params < 1_800_000_000


def build_optimizer(model, lr, weight_decay, optimizer_mode="auto", device=None):
    param_groups = _build_param_groups(model, weight_decay)
    total_params = sum(p.numel() for g in param_groups for p in g["params"])
    is_cuda = device is not None and device.type == "cuda"

    chosen = optimizer_mode
    if chosen == "auto":
        vram_gb = (
            torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            if is_cuda
            else 0.0
        )
        chosen = select_optimizer_mode(total_params, vram_gb, is_cuda)

    if chosen == "paged_adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8), "paged_adamw8bit"
        except Exception as exc:
            print(f"[train_colab_sft] bitsandbytes PagedAdamW8bit unavailable ({exc}); falling back to offload", flush=True)
            chosen = "offload"

    if chosen == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8), "adamw8bit"
        except Exception as exc:
            print(f"[train_colab_sft] bitsandbytes unavailable ({exc}); falling back to offload", flush=True)
            chosen = "offload"

    if chosen == "offload":
        from gptmodel.training.zero import OffloadAdamW

        return OffloadAdamW(param_groups, lr=lr, weight_decay=weight_decay, pinned=is_cuda), "offload"

    if chosen == "fused" and is_cuda:
        try:
            return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True), "fused"
        except Exception:
            pass

    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8), "adamw"


def build_scheduler(optimizer, total_steps, warmup_ratio=0.05):
    total_steps = max(int(total_steps), 1)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio))) if total_steps > 2 else 0
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0.0)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=0.0
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
    )


def _fmt_duration(seconds):
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


def _save_bundle(
    model,
    save_dir,
    tokenizer_src,
    metrics=None,
    trainer_state=None,
    backup_dir=None,
    backup_subdir=None,
):
    raw = _unwrap_model(model)
    raw.fc_out.weight = raw.token_embedding.weight
    dst = Path(save_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = model_config_dict(raw)
    save_model_safetensors(raw, str(dst / "model.safetensors"), extra=cfg)
    with open(dst / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    _copy_tokenizer_files(tokenizer_src, dst)

    if metrics is not None:
        with open(dst / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    if trainer_state is not None:
        torch.save(trainer_state, str(dst / "trainer_state.pt"))

    msg = f"[save] {dst}"
    if backup_dir:
        b_dst = Path(backup_dir) / (backup_subdir or dst.name)
        b_dst.mkdir(parents=True, exist_ok=True)
        for item in dst.iterdir():
            if item.is_file():
                shutil.copy2(str(item), str(b_dst / item.name))
        msg += f" (backed up -> {b_dst})"
    print(msg, flush=True)


def _load_optimizer_state(optimizer, saved_opt_state, chosen_opt, device):
    if chosen_opt == "paged_adamw8bit" and hasattr(optimizer, "get_state_buffer"):
        try:
            optimizer.load_state_dict(saved_opt_state, move_to_device=False)
        except TypeError:
            optimizer.load_state_dict(saved_opt_state)
        for p, st in optimizer.state.items():
            for k in list(st.keys()):
                v = st[k]
                if not torch.is_tensor(v):
                    continue
                if k in ("state1", "state2"):
                    buf = optimizer.get_state_buffer(p, dtype=v.dtype)
                    buf.copy_(v)
                    st[k] = buf
                elif v.device != p.device:
                    st[k] = v.to(device=p.device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return
    optimizer.load_state_dict(saved_opt_state)


def _find_resume_dir(out_dir, backup_dir=None):
    candidates = [Path(out_dir) / "latest"]
    if backup_dir:
        candidates.append(Path(backup_dir) / "latest")
    for cand in candidates:
        if (cand / "model.safetensors").exists() and (cand / "trainer_state.pt").exists():
            return cand
    return None


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, device_type, amp_dtype, use_amp, packed=True, use_chunked_ce=True, ce_chunk_size=128):
    model.eval()
    total_loss = 0.0
    batches = 0
    for batch in loader:
        if packed:
            input_ids, labels, position_ids, document_ids = batch
            position_ids = position_ids.to(device, non_blocking=True)
            document_ids = document_ids.to(device, non_blocking=True)
        else:
            input_ids, labels = batch
            position_ids = None
            document_ids = None
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        loss = compute_loss(
            model,
            input_ids,
            labels,
            criterion,
            device_type,
            amp_dtype,
            use_amp,
            position_ids=position_ids,
            document_ids=document_ids,
            return_outputs=False,
            use_chunked_ce=use_chunked_ce,
            chunk_size=ce_chunk_size,
        )
        total_loss += float(loss.item())
        batches += 1
    avg_loss = total_loss / max(batches, 1)
    model.train()
    return {"val_loss": avg_loss, "val_ppl": math.exp(min(avg_loss, 20.0)), "val_batches": batches}


def _write_model_card(bundle_dir, base_name, metrics):
    readme = Path(bundle_dir) / "README.md"
    val_loss = metrics.get("best_val_loss", metrics.get("val_loss", "n/a"))
    steps = metrics.get("global_step", "n/a")
    lines = [
        "---",
        "license: apache-2.0",
        "tags:",
        "- coding-agent",
        "- tool-use",
        "- gptmodel",
        "---",
        "",
        f"# {Path(bundle_dir).name}",
        "",
        f"Full-weight fine-tuned coding-agent checkpoint initialized from `{base_name}`.",
        "",
        f"- Optimizer steps: `{steps}`",
        f"- Best validation loss: `{val_loss}`",
        "- Serving: `gptmodel-serve --checkpoint ./model.safetensors` or `gptmodel-gateway`.",
        "",
    ]
    readme.write_text("\n".join(lines), encoding="utf-8")


def upload_to_huggingface(bundle_dir, repo_id, token=None, private=True, base_name="Qwen/Qwen3-4B", metrics=None):
    from huggingface_hub import HfApi

    _write_model_card(bundle_dir, base_name=base_name, metrics=metrics or {})
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(bundle_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["trainer_state.pt", "*.tmp"],
        commit_message="Upload fine-tuned coding-agent checkpoint",
    )
    print(f"[train_colab_sft] uploaded {bundle_dir} -> https://huggingface.co/{repo_id}", flush=True)


def run_smoke_test(model, tokenizer, device):
    from gptmodel.inference.generation import generate

    raw = _unwrap_model(model)
    raw.eval()
    prompts = [
        [
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": "How do I list files in a folder using Python?"},
        ],
    ]
    outputs = []
    for msgs in prompts:
        prompt_ids = tokenizer.format_messages(msgs, add_generation_prompt=True)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gen_ids = generate(
            raw,
            tokenizer,
            prompt_tensor,
            max_new_tokens=64,
            temperature=0.0,
            stop_ids={tokenizer.eos_id, tokenizer.pad_id},
            no_repeat_ngram_size=8,
            repeat_cycle_limit=3,
        )
        text = tokenizer.decode(gen_ids, skip_special=True)
        outputs.append(text)
        print(f"[smoke_test] -> {text!r}", flush=True)
    return outputs


def train_sft(
    base_dir,
    train_jsonl,
    val_jsonl,
    out_dir,
    backup_dir=None,
    hf_repo=None,
    hf_token=None,
    hf_private=True,
    tokenizer_path=None,
    max_seq_len=2048,
    batch_size=1,
    grad_accum=16,
    epochs=1,
    max_steps=0,
    lr=1.5e-5,
    weight_decay=0.01,
    warmup_ratio=0.05,
    clip_norm=1.0,
    save_every=200,
    eval_every=200,
    log_every=10,
    packed=True,
    chunked_ce=True,
    ce_chunk_size=128,
    compile_model=False,
    optimizer_mode="auto",
    grad_checkpointing=True,
    resume=False,
    smoke_test=False,
    max_train_samples=0,
    max_val_samples=0,
    seed=42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_amp, device_type, amp_dtype, scaler = resolve_amp(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok_src = tokenizer_path or base_dir
    tokenizer = QwenTokenizer.load(tok_src)

    resume_dir = _find_resume_dir(out_dir, backup_dir) if resume else None
    load_src = str(resume_dir) if resume_dir is not None else str(base_dir)
    print(f"[train_colab_sft] loading model from {load_src} onto {device}", flush=True)
    model = _load_model_any(load_src, device)
    model.use_checkpointing = bool(grad_checkpointing)
    if device.type == "cuda" and amp_dtype == torch.bfloat16:
        model = model.to(dtype=torch.bfloat16)
    model.fc_out.weight = model.token_embedding.weight
    model.train()

    train_rows = _load_jsonl(train_jsonl, max_samples=max_train_samples)
    val_rows = _load_jsonl(val_jsonl, max_samples=max_val_samples) if val_jsonl and Path(val_jsonl).exists() else []

    train_ds = TextDataset(train_rows, tokenizer, max_seq_len)
    if len(train_ds) == 0:
        raise ValueError(f"Training dataset is empty: {train_jsonl}")
    val_ds = TextDataset(val_rows, tokenizer, max_seq_len) if val_rows else None

    if packed:
        p_stats = packing_stats(train_ds.examples, max_seq_len)
        train_packed = PackedDataset(train_ds.examples, max_seq_len, tokenizer.pad_id)
        train_loader = DataLoader(
            train_packed,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=packed_collate_fn,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = None
        if val_ds is not None and len(val_ds) > 0:
            val_packed = PackedDataset(val_ds.examples, max_seq_len, tokenizer.pad_id)
            val_loader = DataLoader(
                val_packed,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=packed_collate_fn,
                pin_memory=(device.type == "cuda"),
            )
        print(
            f"[train_colab_sft] packed train: {p_stats['n_examples']} examples -> "
            f"{p_stats['n_packs']} packs (util={p_stats['packed_utilization']:.1%})",
            flush=True,
        )
    else:
        cfn = functools.partial(collate_fn, pad_id=tokenizer.pad_id)
        train_sampler = BucketBatchSampler(train_ds.lengths, batch_size=batch_size, shuffle=True)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            collate_fn=cfn,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = None
        if val_ds is not None and len(val_ds) > 0:
            val_sampler = BucketBatchSampler(val_ds.lengths, batch_size=batch_size, shuffle=False)
            val_loader = DataLoader(
                val_ds,
                batch_sampler=val_sampler,
                collate_fn=cfn,
                pin_memory=(device.type == "cuda"),
            )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(grad_accum, 1)))
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * max(epochs, 1)

    optimizer, chosen_opt = build_optimizer(
        model, lr=lr, weight_decay=weight_decay, optimizer_mode=optimizer_mode, device=device
    )
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_ratio=warmup_ratio)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    global_step = 0
    start_epoch = 0
    resume_micro_step = 0
    best_val_loss = float("inf")
    if resume_dir is not None:
        state = torch.load(str(resume_dir / "trainer_state.pt"), map_location="cpu")
        try:
            _load_optimizer_state(optimizer, state["optimizer"], chosen_opt, device)
            scheduler.load_state_dict(state["scheduler"])
        except Exception as exc:
            print(f"[train_colab_sft] warning: partial resume state ({exc})", flush=True)
        global_step = int(state.get("global_step", 0))
        start_epoch = int(state.get("epoch", 0))
        resume_micro_step = int(state.get("micro_step", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        del state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            vram_after = torch.cuda.memory_allocated(device) / (1024 ** 3)
            print(
                f"[train_colab_sft] resumed at global_step={global_step} epoch={start_epoch} "
                f"micro_step={resume_micro_step} best_val={best_val_loss:.4f} vram={vram_after:.1f}GB",
                flush=True,
            )
        else:
            print(
                f"[train_colab_sft] resumed at global_step={global_step} epoch={start_epoch} "
                f"micro_step={resume_micro_step} best_val={best_val_loss:.4f}",
                flush=True,
            )

    for blk in model.blocks:
        attn = getattr(blk, "self_attention", None)
        rope = getattr(attn, "rope", None)
        if rope is not None and hasattr(rope, "prewarm"):
            rope.prewarm(max(max_seq_len, model.max_length), device)

    total_params = sum(p.numel() for p in set(model.parameters()) if p.requires_grad)
    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    use_compile = should_enable_compile(compile_model, total_params, vram_gb, device.type == "cuda")
    if use_compile:
        model = torch.compile(model)
    elif compile_model and device.type == "cuda":
        print(
            f"[train_colab_sft] skipping torch.compile on {vram_gb:.1f}GB GPU to avoid backward OOM",
            flush=True,
        )

    print(
        f"[train_colab_sft] optimizer={chosen_opt} compile={use_compile} amp={amp_dtype if use_amp else 'off'} "
        f"packed={packed} chunked_ce={chunked_ce} total_steps={total_steps} grad_accum={grad_accum}",
        flush=True,
    )

    t0 = time.time()
    train_start = t0
    steps_at_start = global_step
    running_loss = 0.0
    running_tokens = 0
    running_micro = 0
    last_val_metrics = {}
    optimizer.zero_grad(set_to_none=True)

    stop_training = global_step >= total_steps
    for epoch in range(start_epoch, max(epochs, 1)):
        if stop_training:
            break
        skip_until = resume_micro_step if epoch == start_epoch else 0
        for step_idx, batch in enumerate(train_loader):
            if step_idx < skip_until:
                continue
            if global_step >= total_steps:
                stop_training = True
                break

            if packed:
                input_ids, labels, position_ids, document_ids = batch
                position_ids = position_ids.to(device, non_blocking=True)
                document_ids = document_ids.to(device, non_blocking=True)
            else:
                input_ids, labels = batch
                position_ids = None
                document_ids = None

            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            loss = compute_loss(
                model,
                input_ids,
                labels,
                criterion,
                device_type,
                amp_dtype,
                use_amp,
                position_ids=position_ids,
                document_ids=document_ids,
                return_outputs=False,
                use_chunked_ce=chunked_ce,
                chunk_size=ce_chunk_size,
            )

            scaled_loss = loss / max(grad_accum, 1)
            scaler.scale(scaled_loss).backward()

            running_loss += float(loss.item())
            running_tokens += int(input_ids.numel())
            running_micro += 1

            is_last_batch = (step_idx + 1 == len(train_loader))
            if (step_idx + 1) % max(grad_accum, 1) == 0 or is_last_batch:
                if global_step == 0 and device.type == "cuda":
                    torch.cuda.empty_cache()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % max(log_every, 1) == 0 or global_step == 1 or global_step == total_steps:
                    now = time.time()
                    elapsed = max(now - t0, 1e-6)
                    avg_l = running_loss / max(running_micro, 1)
                    tps = running_tokens / elapsed
                    cur_lr = optimizer.param_groups[0]["lr"]
                    pct = 100.0 * global_step / max(total_steps, 1)
                    done_steps = max(global_step - steps_at_start, 1)
                    sec_per_step = (now - train_start) / done_steps
                    eta_str = _fmt_duration(sec_per_step * max(total_steps - global_step, 0))
                    vram_str = ""
                    if device.type == "cuda":
                        alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
                        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        vram_str = f" vram={alloc:.1f}/{peak:.1f}GB"
                    print(
                        f"[step {global_step}/{total_steps} ({pct:.1f}%)] loss={avg_l:.4f} "
                        f"ppl={math.exp(min(avg_l, 20.0)):.2f} lr={cur_lr:.2e} "
                        f"gnorm={float(grad_norm):.2f} tok/s={tps:,.0f}{vram_str} eta={eta_str}",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_tokens = 0
                    running_micro = 0
                    t0 = now

                do_eval = val_loader is not None and eval_every > 0 and (global_step % eval_every == 0)
                if do_eval:
                    last_val_metrics = evaluate_loader(
                        model,
                        val_loader,
                        criterion,
                        device,
                        device_type,
                        amp_dtype,
                        use_amp,
                        packed=packed,
                        use_chunked_ce=chunked_ce,
                        ce_chunk_size=ce_chunk_size,
                    )
                    print(
                        f"[eval step {global_step}] val_loss={last_val_metrics['val_loss']:.4f} "
                        f"val_ppl={last_val_metrics['val_ppl']:.2f}",
                        flush=True,
                    )
                    if last_val_metrics["val_loss"] < best_val_loss:
                        best_val_loss = last_val_metrics["val_loss"]
                        _save_bundle(
                            model,
                            out_path / "best",
                            tokenizer_src=tok_src,
                            metrics={"global_step": global_step, "best_val_loss": best_val_loss, **last_val_metrics},
                            backup_dir=backup_dir,
                            backup_subdir="best",
                        )

                if save_every > 0 and (global_step % save_every == 0):
                    state = {
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "micro_step": step_idx + 1,
                        "best_val_loss": best_val_loss,
                    }
                    _save_bundle(
                        model,
                        out_path / "latest",
                        tokenizer_src=tok_src,
                        metrics={"global_step": global_step, "best_val_loss": best_val_loss, **last_val_metrics},
                        trainer_state=state,
                        backup_dir=backup_dir,
                        backup_subdir="latest",
                    )

                if global_step >= total_steps:
                    stop_training = True
                    break

    if val_loader is not None:
        last_val_metrics = evaluate_loader(
            model,
            val_loader,
            criterion,
            device,
            device_type,
            amp_dtype,
            use_amp,
            packed=packed,
            use_chunked_ce=chunked_ce,
            ce_chunk_size=ce_chunk_size,
        )
        print(
            f"[eval final step {global_step}] val_loss={last_val_metrics['val_loss']:.4f} "
            f"val_ppl={last_val_metrics['val_ppl']:.2f}",
            flush=True,
        )

    final_metrics = {
        "global_step": global_step,
        "best_val_loss": min(best_val_loss, last_val_metrics.get("val_loss", best_val_loss)),
        **last_val_metrics,
    }
    final_state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": global_step,
        "epoch": epochs,
        "micro_step": 0,
        "best_val_loss": final_metrics["best_val_loss"],
    }
    _save_bundle(
        model,
        out_path / "latest",
        tokenizer_src=tok_src,
        metrics=final_metrics,
        trainer_state=final_state,
        backup_dir=backup_dir,
        backup_subdir="latest",
    )

    if not (out_path / "best" / "model.safetensors").exists() or (
        "val_loss" in last_val_metrics and last_val_metrics["val_loss"] <= best_val_loss
    ):
        _save_bundle(
            model,
            out_path / "best",
            tokenizer_src=tok_src,
            metrics=final_metrics,
            backup_dir=backup_dir,
            backup_subdir="best",
        )

    if smoke_test:
        run_smoke_test(model, tokenizer, device)

    if hf_repo:
        upload_to_huggingface(
            out_path / "best",
            repo_id=hf_repo,
            token=hf_token,
            private=hf_private,
            base_name=str(base_dir),
            metrics=final_metrics,
        )

    return final_metrics


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", required=True)
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--val-jsonl", default=None)
    p.add_argument("--out-dir", default="checkpoints/colab_sft")
    p.add_argument("--backup-dir", default=None)
    p.add_argument("--hf-repo", default=None)
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--hf-public", action="store_true")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--no-packed", action="store_true")
    p.add_argument("--no-chunked-ce", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=128)
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--optimizer",
        choices=["auto", "fused", "adamw8bit", "paged_adamw8bit", "adamw", "offload"],
        default="auto",
    )
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    train_sft(
        base_dir=args.base_dir,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        out_dir=args.out_dir,
        backup_dir=args.backup_dir,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token,
        hf_private=not args.hf_public,
        tokenizer_path=args.tokenizer,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        clip_norm=args.clip_norm,
        save_every=args.save_every,
        eval_every=args.eval_every,
        log_every=args.log_every,
        packed=not args.no_packed,
        chunked_ce=not args.no_chunked_ce,
        ce_chunk_size=args.ce_chunk_size,
        compile_model=args.compile,
        optimizer_mode=args.optimizer,
        grad_checkpointing=not args.no_grad_checkpointing,
        resume=args.resume,
        smoke_test=args.smoke_test,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
