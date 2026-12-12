import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (str(SRC), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
import torch.nn.functional as F

from export_to_hf import export_to_hf
from merge_checkpoints import merge_checkpoints

from gptmodel.core.checkpoint import (
    load_gpt_model_safetensors,
    model_config_dict,
    save_model_safetensors,
    save_state_dict_safetensors,
)
from gptmodel.core.model import GPT
from gptmodel.core.transplant import transplant_weights
from gptmodel.inference.kernels import chunked_linear_cross_entropy
from gptmodel.serving.engine import ModelEngine, PrefixKVCache
from gptmodel.training.dpo import (
    compute_sequence_logprobs,
    orpo_loss,
    simpo_loss,
    train_preference,
)
from gptmodel.training.grpo import (
    GRPOTrainer,
    compute_dr_grpo_advantages,
    dapo_loss,
    gspo_loss,
    has_reward_variance,
    rule_based_tool_call_reward,
)
from gptmodel.training.peft import (
    LoRALinear,
    apply_peft,
    export_merged_state_dict,
)
from gptmodel.training.trainer import compute_loss


class _DummyTokenizer:
    def __init__(self, vocab_size=128):
        self.vocab_size = vocab_size
        self.pad_id = 0
        self.sos_id = 1
        self.eos_id = 2
        self.im_end_id = 3
        self.assistant_end_id = 3

    def encode(self, text, add_sos_eos=False):
        ids = [4 + (ord(c) % (self.vocab_size - 4)) for c in str(text)]
        if not ids:
            ids = [4]
        if add_sos_eos:
            return [self.sos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special=True):
        out = []
        special = {self.pad_id, self.sos_id, self.eos_id, self.im_end_id}
        for i in ids:
            ii = int(i)
            if skip_special and ii in special:
                continue
            out.append(chr(97 + (ii % 26)))
        return "".join(out)

    def format_messages(self, messages, add_generation_prompt=True):
        ids = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            ids.append(1)
            ids.extend(self.encode(role + ":" + content, add_sos_eos=False))
            ids.append(self.im_end_id)
        if add_generation_prompt:
            ids.extend([1, 5, 6])
        return ids


def _make_qwen3_tiny(vocab_size=128, max_length=128, neftune_alpha=0.0, qkv_bias=False, qk_norm=True):
    torch.manual_seed(7)
    model = GPT(
        vocab_size=vocab_size,
        pad_id=0,
        embed_size=64,
        num_layers=2,
        heads=4,
        kv_heads=2,
        head_dim=16,
        intermediate_size=96,
        qkv_bias=qkv_bias,
        qk_norm=qk_norm,
        rms_norm_eps=1e-6,
        rope_base=1000000.0,
        rope_interleaved=False,
        scale_embeddings=False,
        dropout=0.0,
        max_length=max_length,
        neftune_alpha=neftune_alpha,
    )
    model.fc_out.weight = model.token_embedding.weight
    return model


class TestPriorityUpgrades(unittest.TestCase):
    def test_exact_low_rank_dora_norm_and_forward_parity(self):
        torch.manual_seed(0)
        lin = nn.Linear(96, 144, bias=True)
        dora = LoRALinear(lin, rank=12, alpha=24, use_rslora=True, use_dora=True)
        with torch.no_grad():
            dora.lora_B.normal_(0.0, 0.05)
            dora.magnitude.mul_(1.1)

        naive_w = dora.base.weight.float() + (dora.lora_B.float() @ dora.lora_A.float()) * dora.scaling
        naive_norm = naive_w.norm(dim=1).clamp(min=1e-12)
        fast_norm = dora._dora_row_norm()
        self.assertTrue(torch.allclose(fast_norm, naive_norm, atol=1e-4, rtol=1e-4))

        x = torch.randn(2, 5, 96)
        out_fast = dora(x)
        out_merged = F.linear(x, dora.merged_weight(), dora.base.bias)
        self.assertTrue(torch.allclose(out_fast, out_merged, atol=1e-4, rtol=1e-4))

        out_fast.pow(2).mean().backward()
        self.assertIsNotNone(dora.lora_A.grad)
        self.assertIsNotNone(dora.lora_B.grad)
        self.assertIsNotNone(dora.magnitude.grad)
        self.assertTrue(torch.isfinite(dora.lora_A.grad).all())
        self.assertTrue(torch.isfinite(dora.lora_B.grad).all())
        self.assertTrue(torch.isfinite(dora.magnitude.grad).all())

    def test_fused_qkv_gate_up_parity_peft_and_safe_unfuse_save(self):
        for qkv_bias, qk_norm in ((False, True), (True, False)):
            base = _make_qwen3_tiny(qkv_bias=qkv_bias, qk_norm=qk_norm)
            base.eval()
            fused = _make_qwen3_tiny(qkv_bias=qkv_bias, qk_norm=qk_norm)
            fused.load_state_dict(base.state_dict())
            fused.fuse_projections()
            fused.eval()

            self.assertIsNotNone(fused.blocks[0].self_attention.qkv_proj)
            self.assertIsNone(fused.blocks[0].self_attention.queries)
            self.assertIsNotNone(fused.blocks[0].feed_forward.gate_up_proj)
            self.assertIsNone(fused.blocks[0].feed_forward.w1)

            inp = torch.randint(4, 120, (2, 16))
            with torch.no_grad():
                logits_b, kb, vb = base(inp)
                logits_f, kf, vf = fused(inp)
            self.assertTrue(torch.allclose(logits_b, logits_f, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(kb[0], kf[0], atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(vb[0], vf[0], atol=1e-4, rtol=1e-4))

            fused.train()
            peft_info = apply_peft(fused, mode="dora", rank=8, alpha=16)
            self.assertGreater(peft_info["wrapped_count"], 0)
            self.assertIsInstance(fused.blocks[0].self_attention.qkv_proj, LoRALinear)
            self.assertIsInstance(fused.blocks[0].feed_forward.gate_up_proj, LoRALinear)

            with torch.no_grad():
                for mod in fused.modules():
                    if isinstance(mod, LoRALinear):
                        mod.lora_B.normal_(0.0, 0.02)

            logits_train, _, _ = fused(inp)
            logits_train.pow(2).mean().backward()

            fused.eval()
            with torch.no_grad():
                ref_logits, _, _ = fused(inp)

            with tempfile.TemporaryDirectory() as td:
                ckpt_p = Path(td) / "model.safetensors"
                merged_sd = export_merged_state_dict(fused)
                cfg = model_config_dict(fused)
                save_state_dict_safetensors(merged_sd, cfg, str(ckpt_p))

                reloaded = load_gpt_model_safetensors(str(ckpt_p), torch.device("cpu"))
                reloaded.eval()
                self.assertIsNone(reloaded.blocks[0].self_attention.qkv_proj)
                self.assertIsNotNone(reloaded.blocks[0].self_attention.queries)
                self.assertIsNone(reloaded.blocks[0].feed_forward.gate_up_proj)
                self.assertIsNotNone(reloaded.blocks[0].feed_forward.w1)
                with torch.no_grad():
                    rel_logits, _, _ = reloaded(inp)
                self.assertTrue(torch.allclose(ref_logits, rel_logits, atol=1e-4, rtol=1e-4))

            reloaded.fuse_projections()
            reloaded.unfuse_projections()
            with torch.no_grad():
                unf_logits, _, _ = reloaded(inp)
            self.assertTrue(torch.allclose(ref_logits, unf_logits, atol=1e-4, rtol=1e-4))

    def test_chunked_ce_z_loss_and_dft_exact_grad_parity(self):
        torch.manual_seed(11)
        for z_w, dft_w in ((1e-3, 0.0), (0.0, 0.5), (2e-3, 1.0)):
            h_ref = torch.randn(2, 9, 32, requires_grad=True)
            w_ref = torch.randn(50, 32, requires_grad=True)
            b_ref = torch.randn(50, requires_grad=True)
            targets = torch.randint(0, 50, (2, 9))
            targets[0, 0] = -100
            targets[1, 4] = -100

            h_chk = h_ref.detach().clone().requires_grad_(True)
            w_chk = w_ref.detach().clone().requires_grad_(True)
            b_chk = b_ref.detach().clone().requires_grad_(True)

            logits = F.linear(h_ref.reshape(-1, 32), w_ref, b_ref)
            flat_t = targets.reshape(-1)
            valid = flat_t != -100
            lse = torch.logsumexp(logits, dim=-1)
            safe_t = torch.where(valid, flat_t, torch.zeros_like(flat_t))
            tgt_l = logits.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            ce = lse - tgt_l
            if dft_w > 0.0:
                prob_t = torch.exp(-ce).detach()
                tok_w = (1.0 - dft_w) + dft_w * prob_t
                ce = ce * tok_w
            total = ce + z_w * (lse * lse)
            loss_ref = total[valid].mean()
            loss_ref.backward()

            loss_chk = chunked_linear_cross_entropy(
                h_chk,
                w_chk,
                targets,
                bias=b_chk,
                ignore_index=-100,
                chunk_size=4,
                z_loss_weight=z_w,
                dft_weight=dft_w,
            )
            loss_chk.backward()

            self.assertTrue(torch.allclose(loss_ref, loss_chk, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(h_ref.grad, h_chk.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(w_ref.grad, w_chk.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(b_ref.grad, b_chk.grad, atol=1e-4, rtol=1e-4))

        model = _make_qwen3_tiny()
        x = torch.randint(4, 120, (2, 12))
        y = torch.randint(4, 120, (2, 12))
        crit = nn.CrossEntropyLoss(ignore_index=-100)
        loss = compute_loss(
            model, x, y, crit, "cpu", torch.float32, False,
            use_chunked_ce=True, z_loss_weight=1e-4, dft_weight=0.25,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_neftune_train_only_noise(self):
        model = _make_qwen3_tiny(neftune_alpha=5.0)
        x = torch.randint(4, 120, (1, 10))

        model.eval()
        with torch.no_grad():
            e1, _, _ = model(x)
            e2, _, _ = model(x)
        self.assertTrue(torch.equal(e1, e2))

        model.train()
        with torch.no_grad():
            t1, _, _ = model(x)
            t2, _, _ = model(x)
        self.assertFalse(torch.allclose(t1, t2, atol=1e-6))

        model.neftune_alpha = 0.0
        with torch.no_grad():
            d1, _, _ = model(x)
            d2, _, _ = model(x)
        self.assertTrue(torch.equal(d1, d2))

    def test_checkpoint_souping_methods(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_m = _make_qwen3_tiny()
            m1 = _make_qwen3_tiny()
            m2 = _make_qwen3_tiny()
            m1.load_state_dict(base_m.state_dict())
            m2.load_state_dict(base_m.state_dict())
            with torch.no_grad():
                for p in m1.parameters():
                    p.add_(0.03)
                for p in m2.parameters():
                    p.sub_(0.02)

            for name, m in (("base", base_m), ("ckpt1", m1), ("ckpt2", m2)):
                d = root / name
                d.mkdir()
                save_model_safetensors(m, str(d / "model.safetensors"))
                (d / "tokenizer.json").write_text("{}", encoding="utf-8")

            for method in ("linear", "slerp", "ties", "dare"):
                out_d = root / f"merged_{method}"
                summary = merge_checkpoints(
                    [str(root / "ckpt1"), str(root / "ckpt2")],
                    str(out_d),
                    method=method,
                    weights=[0.3, 0.7],
                    base_path=str(root / "base") if method in ("ties", "dare") else None,
                    density=0.5,
                )
                self.assertEqual(summary["method"], method)
                self.assertTrue((out_d / "model.safetensors").exists())
                self.assertTrue((out_d / "config.json").exists())
                self.assertTrue((out_d / "tokenizer.json").exists())
                self.assertTrue((out_d / "merge_manifest.json").exists())
                loaded = load_gpt_model_safetensors(str(out_d / "model.safetensors"), torch.device("cpu"))
                if method == "linear":
                    expected = 0.3 * m1.blocks[0].norm1.weight + 0.7 * m2.blocks[0].norm1.weight
                    self.assertTrue(torch.allclose(loaded.blocks[0].norm1.weight, expected, atol=1e-5))

    def test_export_to_hf_and_roundtrip_transplant(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = _make_qwen3_tiny()
            model.fuse_projections()
            model.eval()
            src_dir = root / "gpt_ckpt"
            src_dir.mkdir()
            save_model_safetensors(model, str(src_dir / "model.safetensors"))
            (src_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")

            inp = torch.randint(4, 120, (1, 12))
            with torch.no_grad():
                orig_logits, _, _ = model(inp)

            for shard_gb, expect_index in ((4.5, False), (0.00005, True)):
                hf_dir = root / f"hf_{expect_index}"
                res = export_to_hf(str(src_dir), str(hf_dir), dtype=torch.float32, max_shard_gb=shard_gb)
                self.assertEqual(res["config"]["architectures"], ["Qwen3ForCausalLM"])
                self.assertEqual(res["config"]["model_type"], "qwen3")
                self.assertTrue((hf_dir / "config.json").exists())
                self.assertTrue((hf_dir / "generation_config.json").exists())
                self.assertTrue((hf_dir / "tokenizer.json").exists())
                self.assertEqual((hf_dir / "model.safetensors.index.json").exists(), expect_index)

                rt_st = root / f"rt_{expect_index}" / "model.safetensors"
                transplant_weights(str(hf_dir), str(rt_st), max_context=128)
                rt_model = load_gpt_model_safetensors(str(rt_st), torch.device("cpu"))
                rt_model.eval()
                with torch.no_grad():
                    rt_logits, _, _ = rt_model(inp)
                self.assertTrue(torch.allclose(orig_logits, rt_logits, atol=1e-5, rtol=1e-5))

    def test_stage4_simpo_orpo_and_rlvr_algorithms(self):
        model = _make_qwen3_tiny()
        tok = _DummyTokenizer()
        ids = torch.randint(4, 120, (2, 14))
        mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]])

        lp_full = compute_sequence_logprobs(model, ids, mask, normalize_length=True, use_chunked=False)
        lp_chunk = compute_sequence_logprobs(model, ids, mask, normalize_length=True, use_chunked=True, chunk_size=5)
        self.assertTrue(torch.allclose(lp_full, lp_chunk, atol=1e-4, rtol=1e-4))

        good = torch.tensor([-0.4, -0.5])
        bad = torch.tensor([-2.0, -2.5])
        self.assertLess(simpo_loss(good, bad).item(), simpo_loss(bad, good).item())
        self.assertLess(orpo_loss(good, bad).item(), orpo_loss(bad, good).item())

        examples = [
            {"prompt": [{"role": "user", "content": "list files"}], "chosen": "use ls", "rejected": "idk"},
            {"prompt": "hello world", "chosen": "print hello", "rejected": "bad answer"},
        ]
        for method in ("simpo", "orpo"):
            m_run = _make_qwen3_tiny()
            w_before = m_run.blocks[0].norm1.weight.detach().clone()
            _, hist = train_preference(
                m_run,
                tok,
                examples,
                torch.device("cpu"),
                method=method,
                epochs=1,
                batch_size=2,
                lr=1e-3,
                use_chunked=True,
            )
            self.assertEqual(len(hist), 1)
            self.assertTrue(torch.isfinite(torch.tensor(hist[0])))
            self.assertFalse(torch.equal(w_before, m_run.blocks[0].norm1.weight))

        valid_tc = '<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
        self.assertEqual(rule_based_tool_call_reward(valid_tc, allowed_tools=["Bash"]), 1.0)
        self.assertEqual(rule_based_tool_call_reward(valid_tc, allowed_tools=["Read"]), 0.0)
        self.assertEqual(rule_based_tool_call_reward('<tool_call>not json</tool_call>'), 0.0)
        self.assertFalse(has_reward_variance([1.0, 1.0, 1.0]))
        self.assertTrue(has_reward_variance([1.0, 0.0]))
        adv = compute_dr_grpo_advantages([1.0, 0.0])
        self.assertTrue(torch.allclose(adv, torch.tensor([0.5, -0.5])))

        lp = torch.tensor([[-0.5, -0.6, -0.4], [-1.0, -1.1, -0.9]], requires_grad=True)
        old_lp = lp.detach() - 0.1
        ref_lp = lp.detach() - 0.05
        m_t = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        dl = dapo_loss(lp, old_lp, adv, mask=m_t, clip_low=0.2, clip_high=0.28, ref_token_log_probs=ref_lp, kl_weight=0.01)
        self.assertTrue(torch.isfinite(dl))
        gl = gspo_loss(lp, old_lp, adv, mask=m_t, clip_low=0.2, clip_high=0.28, ref_token_log_probs=ref_lp, kl_weight=0.01)
        self.assertTrue(torch.isfinite(gl))
        (dl + gl).backward()
        self.assertTrue(torch.isfinite(lp.grad).all())

        rl_m = _make_qwen3_tiny()
        opt = torch.optim.AdamW(rl_m.parameters(), lr=1e-4)
        trainer = GRPOTrainer(rl_m, None, tok, opt, group_size=2, algorithm="dapo", dynamic_filter=True, kl_weight=0.0)
        skip_res = trainer.train_step("test prompt", reward_fn=lambda _: 1.0)
        self.assertTrue(skip_res["skipped"])

        counter = {"n": 0}
        def alternating_reward(_):
            counter["n"] += 1
            return float(counter["n"] % 2)

        for alg in ("dapo", "gspo", "dr_grpo"):
            trainer.algorithm = alg
            step_res = trainer.train_step("test prompt", reward_fn=alternating_reward)
            self.assertFalse(step_res["skipped"])
            self.assertTrue(torch.isfinite(torch.tensor(step_res["loss"])))

    def test_prefix_kv_cache_exact_parity_and_hit_tracking(self):
        model = _make_qwen3_tiny(max_length=128)
        model.eval()
        full_ids = torch.randint(4, 120, (1, 30))
        with torch.no_grad():
            full_logits, full_k, full_v = model(full_ids, last_only=True)
            _, pref_k, pref_v = model(full_ids[:, :20], last_only=True)
            suf_logits, suf_k, suf_v = model(full_ids[:, 20:], past_keys=pref_k, past_values=pref_v, last_only=True)
        self.assertTrue(torch.allclose(full_logits, suf_logits, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(full_k[0], suf_k[0], atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(full_v[0], suf_v[0], atol=1e-4, rtol=1e-4))

        tok = _DummyTokenizer()
        m_cached = _make_qwen3_tiny(max_length=128)
        m_uncached = _make_qwen3_tiny(max_length=128)
        m_uncached.load_state_dict(m_cached.state_dict())

        eng_cached = ModelEngine(
            model=m_cached,
            tokenizer=tok,
            device=torch.device("cpu"),
            max_new_tokens=8,
            context_length=128,
            temperature=0.0,
            enable_prefix_cache=True,
            prefix_cache_min_tokens=16,
        )
        eng_uncached = ModelEngine(
            model=m_uncached,
            tokenizer=tok,
            device=torch.device("cpu"),
            max_new_tokens=8,
            context_length=128,
            temperature=0.0,
            enable_prefix_cache=False,
        )

        sys_msg = {"role": "system", "content": "You are a helpful coding assistant with tool access."}
        m1 = [sys_msg, {"role": "user", "content": "list files in workspace"}]
        out_c1 = eng_cached.chat_with_options(m1, max_tokens=6, temperature=0.0)
        out_u1 = eng_uncached.chat_with_options(m1, max_tokens=6, temperature=0.0)
        self.assertEqual(out_c1, out_u1)
        self.assertEqual(eng_cached.prefix_cache_misses, 1)
        self.assertEqual(eng_cached.prefix_cache_hits, 0)

        m2 = m1 + [{"role": "assistant", "content": out_c1}, {"role": "user", "content": "now run tests"}]
        out_c2 = eng_cached.chat_with_options(m2, max_tokens=6, temperature=0.0)
        out_u2 = eng_uncached.chat_with_options(m2, max_tokens=6, temperature=0.0)
        self.assertEqual(out_c2, out_u2)
        self.assertEqual(eng_cached.prefix_cache_hits, 1)

        m3 = [sys_msg, {"role": "user", "content": "different user question"}]
        out_c3 = eng_cached.chat_with_options(m3, max_tokens=6, temperature=0.0)
        out_u3 = eng_uncached.chat_with_options(m3, max_tokens=6, temperature=0.0)
        self.assertEqual(out_c3, out_u3)
        self.assertEqual(eng_cached.prefix_cache_hits, 2)

        stream_c = "".join(eng_cached.stream_chat(m3, max_tokens=6, temperature=0.0))
        stream_u = "".join(eng_uncached.stream_chat(m3, max_tokens=6, temperature=0.0))
        self.assertEqual(stream_c, stream_u)
        self.assertEqual(eng_cached.prefix_cache_hits, 3)

        m_other_sys = [
            {"role": "system", "content": "Completely different system prompt with no overlap."},
            {"role": "user", "content": "hi"},
        ]
        eng_cached.chat_with_options(m_other_sys, max_tokens=4, temperature=0.0)
        self.assertEqual(eng_cached.prefix_cache_misses, 2)


if __name__ == "__main__":
    unittest.main()
