import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import train_colab_sft as trainer_mod
from gptmodel.core.checkpoint import load_gpt_model_safetensors
from gptmodel.core.model import GPT, MultiHeadSelfAttention
from gptmodel.core.transplant import transplant_from_hf
from gptmodel.inference.kernels import apply_liger_kernels, fused_linear_cross_entropy
from gptmodel.training.optimizers import AdamMini, ApolloMini, MuonHybrid
from gptmodel.training.packing import pack_sequences, packing_stats
from gptmodel.training.peft import (
    LoRALinear,
    apply_peft,
    build_peft_param_groups,
    export_merged_state_dict,
    has_peft_adapters,
    merge_peft_weights,
)
from test_colab_pipeline import _make_tiny_qwen3_donor


class TestPerfOptimBundles(unittest.TestCase):
    def test_ffd_packing_beats_greedy_and_preserves_docs(self):
        rng = random.Random(123)
        examples = []
        for idx in range(200):
            length = rng.randint(60, 1500)
            toks = [idx % 97 + 1] * length
            labs = [idx % 97 + 1] * length
            examples.append((toks, labs))

        greedy_stats = packing_stats(examples, max_seq_len=2048, strategy="greedy")
        ffd_stats = packing_stats(examples, max_seq_len=2048, strategy="ffd")
        self.assertGreater(ffd_stats["packed_utilization"], greedy_stats["packed_utilization"])
        self.assertGreater(ffd_stats["packed_utilization"], 0.95)
        self.assertLess(ffd_stats["n_packs"], greedy_stats["n_packs"])

        packs = pack_sequences(examples, max_seq_len=2048, pad_id=0, strategy="ffd")
        total_non_pad = 0
        for ids, labels, pos_ids, doc_ids in packs:
            self.assertEqual(len(ids), 2048)
            valid_mask = doc_ids >= 0
            total_non_pad += int(valid_mask.sum().item())
            pad_mask = ~valid_mask
            if pad_mask.any():
                self.assertTrue((ids[pad_mask] == 0).all())
                self.assertTrue((labels[pad_mask] == -100).all())
            for i in range(1, 2048):
                if doc_ids[i] >= 0 and doc_ids[i] != doc_ids[i - 1]:
                    self.assertEqual(int(pos_ids[i].item()), 0)
        self.assertEqual(total_non_pad, ffd_stats["real_tokens"])

    def test_native_gqa_matches_repeat_interleave_and_respects_zero_dropout(self):
        torch.manual_seed(5)
        attn = MultiHeadSelfAttention(
            embed_size=64,
            heads=8,
            kv_heads=2,
            head_dim=16,
            qk_norm=True,
            dropout=0.0,
        )
        attn.train()
        x = torch.randn(2, 12, 64)
        out1, k1, v1 = attn(x, is_causal=True)
        out2, _, _ = attn(x, is_causal=True)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

        q = attn.q_norm(attn.queries(x).view(2, 12, 8, 16).transpose(1, 2))
        k = attn.k_norm(attn.keys(x).view(2, 12, 2, 16).transpose(1, 2))
        v = attn.values(x).view(2, 12, 2, 16).transpose(1, 2)
        cos, sin = attn.rope.get_cos_sin(12, x.device)
        q = attn.rope.apply_rotary(q, cos.unsqueeze(0), sin.unsqueeze(0))
        k = attn.rope.apply_rotary(k, cos.unsqueeze(0), sin.unsqueeze(0))
        k_exp = k.repeat_interleave(4, dim=1)
        v_exp = v.repeat_interleave(4, dim=1)
        ref = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, dropout_p=0.0)
        ref = attn.fc_out(ref.transpose(1, 2).contiguous().view(2, 12, 128))
        self.assertTrue(torch.allclose(out1, ref, atol=1e-5))
        self.assertEqual(k1.shape, (2, 2, 12, 16))
        self.assertEqual(v1.shape, (2, 2, 12, 16))

    def test_selective_activation_checkpointing_and_liger_hook(self):
        torch.manual_seed(9)
        model = GPT(
            vocab_size=128,
            pad_id=0,
            embed_size=32,
            num_layers=4,
            heads=4,
            kv_heads=2,
            head_dim=12,
            dropout=0.0,
            max_length=64,
            use_checkpointing=True,
            qk_norm=True,
        )
        model.checkpoint_every_k = 2
        info = apply_liger_kernels(model)
        self.assertIsInstance(info, dict)
        model.train()

        x = torch.randint(1, 128, (2, 16))
        y = torch.randint(1, 128, (2, 16))
        _, _, _, hidden = model(x, return_hidden_states=True)
        loss = fused_linear_cross_entropy(hidden, model.fc_out.weight, y, chunk_size=8)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.blocks[0].self_attention.queries.weight.grad)
        self.assertIsNotNone(model.blocks[3].feed_forward.w3.weight.grad)

    def test_adam_mini_apollo_mini_muon_convergence_and_resume(self):
        for opt_name, opt_factory in [
            ("adam_mini", lambda m: AdamMini(m.parameters(), lr=3e-2, quantize_momentum=True)),
            ("apollo_mini", lambda m: ApolloMini(m.parameters(), lr=3e-2, rank=1, update_proj_gap=4)),
            (
                "muon",
                lambda m: MuonHybrid(
                    [{"params": list(m.parameters()), "weight_decay": 0.01, "use_muon": True}],
                    lr=3e-3,
                    muon_lr_mult=4.0,
                    quantize_momentum=True,
                ),
            ),
        ]:
            torch.manual_seed(42)
            net = nn.Sequential(nn.Linear(64, 64, bias=False), nn.SiLU(), nn.Linear(64, 64, bias=False))
            x = torch.randn(8, 64)
            target = torch.randn(8, 64)
            opt = opt_factory(net)

            losses = []
            for step in range(12):
                opt.zero_grad()
                loss = F.mse_loss(net(x), target)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
                if step == 5:
                    sd = opt.state_dict()
                    opt2 = opt_factory(net)
                    opt2.load_state_dict(sd)
                    opt = opt2

            self.assertLess(losses[-1], losses[0], msg=f"{opt_name} failed to decrease loss: {losses}")

        torch.manual_seed(1)
        big_lin = nn.Linear(128, 128, bias=False)
        opt_ap = ApolloMini(big_lin.parameters(), lr=1e-3, rank=1)
        big_lin(torch.randn(2, 128)).pow(2).mean().backward()
        opt_ap.step()
        st = opt_ap.state[big_lin.weight]
        state_bytes = st["exp_avg"].numel() * st["exp_avg"].element_size() + st["exp_avg_sq"].numel() * st["exp_avg_sq"].element_size()
        param_bytes = big_lin.weight.numel() * big_lin.weight.element_size()
        self.assertLess(state_bytes, param_bytes * 0.1)

    def test_rslora_and_dora_exact_merge_and_lora_plus_groups(self):
        for mode in ("rslora", "dora"):
            torch.manual_seed(17)
            model = GPT(
                vocab_size=64,
                pad_id=0,
                embed_size=32,
                num_layers=2,
                heads=4,
                kv_heads=2,
                head_dim=12,
                dropout=0.0,
                max_length=32,
                qk_norm=True,
            )
            meta = apply_peft(model, mode=mode, rank=8, alpha=16, dropout=0.0)
            self.assertTrue(has_peft_adapters(model))
            self.assertGreater(meta["wrapped_count"], 0)
            self.assertFalse(model.token_embedding.weight.requires_grad)

            groups = build_peft_param_groups(model, lr=1e-4, weight_decay=0.01, lora_plus_ratio=8.0)
            lrs = sorted(g["lr"] for g in groups)
            self.assertAlmostEqual(lrs[0], 1e-4, places=9)
            self.assertAlmostEqual(lrs[-1], 8e-4, places=9)

            opt = torch.optim.AdamW(groups)
            x = torch.randint(1, 64, (2, 10))
            y = torch.randint(1, 64, (2, 10))
            for _ in range(3):
                opt.zero_grad()
                logits, _, _ = model(x)
                loss = F.cross_entropy(logits.view(-1, 64), y.view(-1))
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                logits_before, _, _ = model(x)

            merged_sd = export_merged_state_dict(model)
            self.assertFalse(any("lora_A" in k or "lora_B" in k or "magnitude" in k for k in merged_sd))

            merge_peft_weights(model)
            self.assertFalse(has_peft_adapters(model))
            self.assertFalse(any(isinstance(m, LoRALinear) for m in model.modules()))
            with torch.no_grad():
                logits_after, _, _ = model(x)

            self.assertTrue(
                torch.allclose(logits_before, logits_after, atol=1e-4, rtol=1e-4),
                msg=f"{mode} merge max diff={(logits_before - logits_after).abs().max().item()}",
            )

    def test_train_sft_both_bundles_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            donor_dir = _make_tiny_qwen3_donor(Path(td) / "donor")
            base_dir = Path(td) / "base"
            transplant_from_hf(str(donor_dir), base_dir, max_context=512, dtype=torch.float32)

            data_dir = Path(td) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            train_samples = [
                {
                    "messages": [
                        {"role": "system", "content": "You are a concise coding assistant."},
                        {"role": "user", "content": f"List files in Desktop task {i}"},
                        {"role": "assistant", "content": '<tool_call>\n{"name": "Bash", "arguments": {"command": "dir Desktop"}}\n</tool_call>'},
                    ]
                }
                for i in range(12)
            ]
            val_samples = [
                {
                    "messages": [
                        {"role": "system", "content": "You are a concise coding assistant."},
                        {"role": "user", "content": "How do I list files in Python?"},
                        {"role": "assistant", "content": "Use os.listdir(path)."},
                    ]
                }
                for _ in range(2)
            ]
            (data_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_samples) + "\n", encoding="utf-8")
            (data_dir / "val.jsonl").write_text("\n".join(json.dumps(r) for r in val_samples) + "\n", encoding="utf-8")

            out_full = Path(td) / "out_full"
            m_full = trainer_mod.train_sft(
                base_dir=str(base_dir),
                train_jsonl=str(data_dir / "train.jsonl"),
                val_jsonl=str(data_dir / "val.jsonl"),
                out_dir=str(out_full),
                max_seq_len=128,
                batch_size=1,
                grad_accum=1,
                epochs=1,
                max_steps=2,
                lr=5e-4,
                save_every=1,
                eval_every=1,
                log_every=1,
                packed=True,
                pack_strategy="ffd",
                chunked_ce=True,
                ce_chunk_size=32,
                compile_mode="off",
                optimizer_mode="apollo_mini",
                grad_checkpointing=True,
                checkpoint_every_k=1,
                peft_mode="none",
            )
            self.assertEqual(m_full["global_step"], 2)
            reloaded_full = load_gpt_model_safetensors(out_full / "best", torch.device("cpu"))
            self.assertEqual(reloaded_full.blocks[0].self_attention.head_dim, 12)

            out_dora = Path(td) / "out_dora"
            backup_dora = Path(td) / "backup_dora"
            m_dora_1 = trainer_mod.train_sft(
                base_dir=str(base_dir),
                train_jsonl=str(data_dir / "train.jsonl"),
                val_jsonl=str(data_dir / "val.jsonl"),
                out_dir=str(out_dora),
                backup_dir=str(backup_dora),
                max_seq_len=128,
                batch_size=1,
                grad_accum=1,
                epochs=1,
                max_steps=2,
                lr=5e-4,
                save_every=1,
                eval_every=1,
                log_every=1,
                packed=True,
                pack_strategy="ffd",
                chunked_ce=True,
                ce_chunk_size=32,
                compile_mode="off",
                optimizer_mode="adamw",
                grad_checkpointing=True,
                peft_mode="dora",
                lora_rank=8,
                lora_plus_ratio=8.0,
            )
            self.assertEqual(m_dora_1["global_step"], 2)
            self.assertTrue((backup_dora / "latest" / "adapter_state.pt").exists())
            self.assertTrue((out_dora / "best" / "model.safetensors").exists())

            reloaded_dora = load_gpt_model_safetensors(out_dora / "best", torch.device("cpu"))
            self.assertFalse(has_peft_adapters(reloaded_dora))

            out_dora_resumed = Path(td) / "out_dora_resumed"
            m_dora_2 = trainer_mod.train_sft(
                base_dir=str(base_dir),
                train_jsonl=str(data_dir / "train.jsonl"),
                val_jsonl=str(data_dir / "val.jsonl"),
                out_dir=str(out_dora_resumed),
                backup_dir=str(backup_dora),
                max_seq_len=128,
                batch_size=1,
                grad_accum=1,
                epochs=2,
                max_steps=3,
                lr=5e-4,
                save_every=1,
                eval_every=1,
                log_every=1,
                packed=True,
                pack_strategy="ffd",
                chunked_ce=True,
                ce_chunk_size=32,
                compile_mode="off",
                optimizer_mode="adamw",
                grad_checkpointing=True,
                peft_mode="dora",
                lora_rank=8,
                lora_plus_ratio=8.0,
                resume=True,
            )
            self.assertEqual(m_dora_2["global_step"], 3)
            reloaded_dora_2 = load_gpt_model_safetensors(out_dora_resumed / "best", torch.device("cpu"))
            self.assertFalse(has_peft_adapters(reloaded_dora_2))


if __name__ == "__main__":
    unittest.main()
