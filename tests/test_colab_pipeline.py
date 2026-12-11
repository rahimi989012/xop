import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import save_file
from tokenizers import AddedToken
from tokenizers import Tokenizer as RustTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_agent_30k as builder
import train_colab_sft as trainer_mod
from gptmodel.core.checkpoint import load_gpt_model_safetensors
from gptmodel.core.transplant import transplant_from_hf
from gptmodel.tokenization.control_tokens import DEFAULT_CONTROL_TOKENS


def _make_tiny_rust_tokenizer(out_dir):
    tok = RustTokenizer(BPE(unk_token="<|endoftext|>"))
    tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    specials = list(DEFAULT_CONTROL_TOKENS.all_special_tokens) + ["<think>", "</think>", "<tool_response>", "</tool_response>"]
    bpe_trainer = BpeTrainer(vocab_size=320, min_frequency=1, special_tokens=specials)
    corpus = [
        "system user assistant List files and directories in Desktop",
        "Write hello world api in python flask and test and run that",
        '{"name": "Bash", "arguments": {"command": "py --version"}}',
        '{"tool_call_id": "call_1", "content": "Python 3.12.4"}',
        "How do I list files in a folder using Python? Use os.listdir(path).",
    ]
    tok.train_from_iterator(corpus, trainer=bpe_trainer)
    for s in specials:
        if tok.token_to_id(s) is None:
            tok.add_special_tokens([AddedToken(s, special=True)])
    tok_path = Path(out_dir) / "tokenizer.json"
    tok.save(str(tok_path))
    return tok.get_vocab_size(with_added_tokens=True)


def _make_tiny_qwen3_donor(donor_dir):
    donor_dir = Path(donor_dir)
    donor_dir.mkdir(parents=True, exist_ok=True)
    vocab = _make_tiny_rust_tokenizer(donor_dir) + 16
    hidden = 32
    heads = 4
    kv_heads = 2
    head_dim = 12
    inter = 48
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    torch.manual_seed(11)
    sd = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.float32) * 0.02,
        "model.layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.float32),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(hidden, dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(q_dim, hidden, dtype=torch.float32) * 0.02,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(kv_dim, hidden, dtype=torch.float32) * 0.02,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(kv_dim, hidden, dtype=torch.float32) * 0.02,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(hidden, q_dim, dtype=torch.float32) * 0.02,
        "model.layers.0.self_attn.q_norm.weight": torch.ones(head_dim, dtype=torch.float32),
        "model.layers.0.self_attn.k_norm.weight": torch.ones(head_dim, dtype=torch.float32),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.float32) * 0.02,
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden, dtype=torch.float32) * 0.02,
        "model.layers.0.mlp.down_proj.weight": torch.randn(hidden, inter, dtype=torch.float32) * 0.02,
        "model.norm.weight": torch.ones(hidden, dtype=torch.float32),
    }
    save_file(sd, str(donor_dir / "model.safetensors"))
    (donor_dir / "config.json").write_text(
        json.dumps({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "intermediate_size": inter,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 1024,
            "bos_token_id": 0,
            "tie_word_embeddings": True,
        }),
        encoding="utf-8",
    )
    return donor_dir


class TestColabPipeline(unittest.TestCase):
    def test_hf_source_converters_and_filtering(self):
        nem = builder.convert_nemotron_opencode({
            "tools": [{"name": "Bash", "description": "Run cmd", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}],
            "messages": [
                {"role": "user", "content": "Check git status"},
                {
                    "role": "assistant",
                    "reasoning_content": "Run git status.",
                    "content": "",
                    "tool_calls": [{"function": {"name": "Bash", "arguments": '{"command": "git status"}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "On branch main"},
                {"role": "assistant", "content": "You are on branch `main`."},
            ],
        })
        self.assertIsNotNone(nem)
        self.assertEqual(nem[0]["role"], "system")
        self.assertIn("# Available functions (JSON):", nem[0]["content"])
        self.assertIn("<think>", nem[2]["content"])
        self.assertIn("<tool_call>", nem[2]["content"])
        self.assertIn(DEFAULT_CONTROL_TOKENS.tool_response_start, nem[3]["content"])

        swe_bad = builder.convert_swe_smith({"resolved": False, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]})
        self.assertIsNone(swe_bad)
        swe_ok = builder.convert_swe_smith({
            "resolved": True,
            "messages": json.dumps([
                {"role": "user", "content": "Fix bug"},
                {"role": "assistant", "content": "<function_call>{\"name\": \"Read\", \"arguments\": {\"file_path\": \"a.py\"}}</function_call>"},
                {"role": "tool", "content": "def f(): pass"},
                {"role": "assistant", "content": "Fixed."},
            ]),
        })
        self.assertIsNotNone(swe_ok)
        self.assertIn("<tool_call>", swe_ok[1]["content"])

        xlam = builder.convert_xlam({
            "query": "Get weather for Tokyo",
            "tools": json.dumps([{"name": "get_weather", "description": "Weather", "parameters": {"city": {"type": "string"}}}]),
            "answers": json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
        })
        self.assertIsNotNone(xlam)
        self.assertIn('"name": "get_weather"', xlam[2]["content"])

        hermes = builder.convert_hermes({
            "conversations": [
                {"from": "system", "value": 'You have tools.\n<tools>[{"name": "calc", "description": "Calc", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}}]</tools>'},
                {"from": "human", "value": "Compute 2+2"},
                {"from": "gpt", "value": '<tool_call>{"name": "calc", "arguments": {"expr": "2+2"}}</tool_call>'},
                {"from": "tool", "value": "<tool_response>4</tool_response>"},
                {"from": "gpt", "value": "The result is 4."},
            ],
        })
        self.assertIsNotNone(hermes)
        self.assertIn("# Available functions (JSON):", hermes[0]["content"])
        self.assertEqual(hermes[-1]["content"], "The result is 4.")

        ocr = builder.convert_opencode_reasoning({
            "question": "Write a function to reverse a string.",
            "r1_generation": "Slice with step -1.",
            "solution": "def rev(s):\n    return s[::-1]",
        })
        self.assertIsNotNone(ocr)
        self.assertIn("<think>\nSlice with step -1.\n</think>", ocr[2]["content"])

    def test_build_dataset_offline_and_custom_iterables(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ds"
            manifest = builder.build_dataset(out_dir=out_dir, total=24, val_ratio=0.1, max_seq_len=1024, offline=True)
            self.assertEqual(manifest["total"], 24)
            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "val.jsonl").exists())

            rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreater(len(rows), 15)
            for r in rows:
                for m in r["messages"]:
                    if m["role"] == "assistant":
                        self.assertNotIn('"name": "EnterPlanMode"', m["content"])

            custom = {
                "nemotron_opencode": [
                    {"messages": [{"role": "user", "content": f"Task {i}"}, {"role": "assistant", "content": f"Done {i}"}]}
                    for i in range(10)
                ],
                "swe_smith": [
                    {"resolved": True, "messages": [{"role": "user", "content": f"Issue {i}"}, {"role": "assistant", "content": f"Patched {i}"}]}
                    for i in range(6)
                ],
                "xlam_60k": [
                    {
                        "query": f"Call fn {i}",
                        "tools": [{"name": "fn", "description": "d", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}],
                        "answers": [{"name": "fn", "arguments": {"x": i}}],
                    }
                    for i in range(6)
                ],
                "hermes_fc": [
                    {"conversations": [{"from": "human", "value": f"Hi {i}"}, {"from": "gpt", "value": f"Hello {i}"}]}
                    for i in range(4)
                ],
                "opencode_reasoning_2": [
                    {"question": f"Solve {i}", "r1_generation": "Think", "solution": f"print({i})"}
                    for i in range(4)
                ],
            }
            out_dir2 = Path(td) / "ds_mixed"
            m2 = builder.build_dataset(out_dir=out_dir2, total=20, val_ratio=0.1, max_seq_len=1024, offline=False, custom_iterables=custom)
            self.assertEqual(m2["total"], 20)

    def test_train_sft_end_to_end_resume_and_mock_hf_upload(self):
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
                        {"role": "assistant", "content": f'<tool_call>\n{{"name": "Bash", "arguments": {{"command": "dir Desktop"}}}}\n</tool_call>'},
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

            out_dir = Path(td) / "out"
            backup_dir = Path(td) / "drive_backup"

            m1 = trainer_mod.train_sft(
                base_dir=str(base_dir),
                train_jsonl=str(data_dir / "train.jsonl"),
                val_jsonl=str(data_dir / "val.jsonl"),
                out_dir=str(out_dir),
                backup_dir=str(backup_dir),
                max_seq_len=128,
                batch_size=1,
                grad_accum=1,
                epochs=1,
                max_steps=2,
                lr=1e-4,
                save_every=1,
                eval_every=1,
                log_every=1,
                packed=True,
                chunked_ce=True,
                ce_chunk_size=32,
                optimizer_mode="adamw",
                grad_checkpointing=False,
                smoke_test=True,
            )
            self.assertEqual(m1["global_step"], 2)
            self.assertTrue((out_dir / "best" / "model.safetensors").exists())
            self.assertTrue((out_dir / "best" / "tokenizer.json").exists())
            self.assertTrue((backup_dir / "latest" / "trainer_state.pt").exists())
            self.assertTrue((backup_dir / "best" / "model.safetensors").exists())

            reloaded = load_gpt_model_safetensors(out_dir / "best", torch.device("cpu"))
            self.assertEqual(reloaded.blocks[0].self_attention.head_dim, 12)

            out_dir_resumed = Path(td) / "out_resumed"
            mock_api_cls = MagicMock()
            mock_api = mock_api_cls.return_value
            with patch("huggingface_hub.HfApi", mock_api_cls):
                m2 = trainer_mod.train_sft(
                    base_dir=str(base_dir),
                    train_jsonl=str(data_dir / "train.jsonl"),
                    val_jsonl=str(data_dir / "val.jsonl"),
                    out_dir=str(out_dir_resumed),
                    backup_dir=str(backup_dir),
                    hf_repo="testuser/qwen3-4b-agent",
                    hf_token="hf_fake_token",
                    max_seq_len=128,
                    batch_size=1,
                    grad_accum=1,
                    epochs=2,
                    max_steps=3,
                    lr=1e-4,
                    save_every=1,
                    eval_every=1,
                    log_every=1,
                    packed=True,
                    chunked_ce=True,
                    ce_chunk_size=32,
                    optimizer_mode="adamw",
                    grad_checkpointing=False,
                    resume=True,
                )
            self.assertEqual(m2["global_step"], 3)
            mock_api.create_repo.assert_called_once()
            mock_api.upload_folder.assert_called_once()
            self.assertTrue((out_dir_resumed / "best" / "README.md").exists())

    def test_select_optimizer_mode_gpu_tiers(self):
        p_4b = 4_022_000_000
        self.assertEqual(trainer_mod.select_optimizer_mode(p_4b, 79.2, True), "fused")
        self.assertEqual(trainer_mod.select_optimizer_mode(p_4b, 39.5, True), "adamw8bit")
        self.assertEqual(trainer_mod.select_optimizer_mode(p_4b, 22.03, True), "apollo_mini")
        self.assertEqual(trainer_mod.select_optimizer_mode(p_4b, 22.03, True, peft_mode="dora"), "fused")
        self.assertEqual(trainer_mod.select_optimizer_mode(p_4b, 14.7, True), "offload")
        self.assertEqual(trainer_mod.select_optimizer_mode(p_4b, 0.0, False), "adamw")
        self.assertEqual(trainer_mod.select_compile_mode("auto", False, p_4b, 79.2, True, "linux"), "block")
        self.assertEqual(trainer_mod.select_compile_mode("auto", False, p_4b, 39.5, True, "linux"), "block")
        self.assertEqual(trainer_mod.select_compile_mode("auto", False, p_4b, 22.03, True, "linux"), "block")
        self.assertEqual(trainer_mod.select_compile_mode("auto", False, p_4b, 14.7, True, "linux"), "off")
        self.assertTrue(trainer_mod.should_enable_compile(True, p_4b, 79.2, True, "linux"))
        self.assertTrue(trainer_mod.should_enable_compile(True, p_4b, 39.5, True, "linux"))
        self.assertFalse(trainer_mod.should_enable_compile(True, p_4b, 22.03, True, "linux"))
        self.assertFalse(trainer_mod.should_enable_compile(True, p_4b, 14.7, True, "linux"))

    def test_paged_optimizer_resume_rebuilds_paged_buffers(self):
        p = torch.nn.Parameter(torch.zeros(4, 4))
        created = []

        class FakePagedOpt:
            def __init__(self):
                self.state = {}

            def load_state_dict(self, sd, move_to_device=True):
                self.state[p] = {
                    "step": 450,
                    "state1": sd["s1"].clone(),
                    "state2": sd["s2"].clone(),
                    "absmax1": torch.ones(1),
                }

            def get_state_buffer(self, param, dtype=torch.uint8):
                buf = torch.zeros_like(param, dtype=dtype)
                created.append((param, dtype, buf))
                return buf

        opt = FakePagedOpt()
        s1 = torch.arange(16, dtype=torch.uint8).view(4, 4)
        s2 = (torch.arange(16, dtype=torch.uint8) + 3).view(4, 4)
        trainer_mod._load_optimizer_state(opt, {"s1": s1, "s2": s2}, "paged_adamw8bit", torch.device("cpu"))
        self.assertEqual(len(created), 2)
        self.assertIs(opt.state[p]["state1"], created[0][2])
        self.assertIs(opt.state[p]["state2"], created[1][2])
        self.assertTrue(torch.equal(opt.state[p]["state1"], s1))
        self.assertTrue(torch.equal(opt.state[p]["state2"], s2))

    def test_colab_notebook_valid_json_and_python_cells(self):
        nb_path = ROOT / "notebooks" / "colab_train.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        cell3_src = "".join(code_cells[2]["source"])
        self.assertIn("!python -u", cell3_src)
        for cell in code_cells:
            lines = []
            in_bang = False
            for line in cell["source"]:
                stripped = line.lstrip()
                if in_bang:
                    in_bang = line.rstrip().endswith("\\")
                    continue
                if stripped.startswith("!"):
                    indent = line[: len(line) - len(stripped)]
                    lines.append(f"{indent}pass\n")
                    in_bang = line.rstrip().endswith("\\")
                    continue
                lines.append(line)
            ast.parse("".join(lines))


if __name__ == "__main__":
    unittest.main()
