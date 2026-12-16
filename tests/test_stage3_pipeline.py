import ast
import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_agent_stage3 as stage3
from gptmodel.tokenization.control_tokens import DEFAULT_CONTROL_TOKENS


class TestStage3Pipeline(unittest.TestCase):
    def test_stage3_ratios_tiers_and_eval_exclusions(self):
        self.assertEqual(stage3.STAGE3_TIER_TOTALS, {"fast": 30000, "recommended": 45000, "deep": 60000})
        args = stage3.parse_args([])
        self.assertEqual(args.tier, "deep")
        self.assertEqual(args.total, 0)
        self.assertEqual(args.max_seq_len, 4096)

        bucket_sums = {}
        for spec in stage3.STAGE3_HF_SOURCES:
            b = spec["bucket"]
            bucket_sums[b] = bucket_sums.get(b, 0.0) + spec["ratio"]
            self.assertIn(spec["name"], stage3.STAGE3_CONVERTERS)
            for entry in spec["repos"]:
                self.assertNotIn(entry["repo"].lower(), stage3.HELD_OUT_EVAL_REPOS)

        self.assertAlmostEqual(bucket_sums["cybersecurity"], 0.33, places=6)
        self.assertAlmostEqual(bucket_sums["elite_coding"], 0.44, places=6)
        self.assertAlmostEqual(bucket_sums["agentic_replay"], 0.18, places=6)
        self.assertAlmostEqual(sum(bucket_sums.values()), 0.95, places=6)

        bad_spec = {
            "name": "bad_eval",
            "repos": [{"repo": "marktrickey/CyberMetric", "config": None, "splits": ["train"]}],
        }
        with self.assertRaises(ValueError):
            stage3._iter_hf_repos_chain(bad_spec)

    def test_cybersecurity_converters(self):
        fenrir = stage3.convert_cyber_reasoning({
            "system": "Some arbitrary system prompt",
            "user": "How do attackers abuse unvalidated JWT alg headers and how do we harden against it?",
            "assistant": "Attackers can pass alg=none or confuse RS256 with HS256. Harden by explicitly pinning allowed algorithms server-side and enforcing signature verification.",
        })
        self.assertIsNotNone(fenrir)
        self.assertIn("defensive cybersecurity", fenrir[0]["content"].lower())
        self.assertIn("HS256", fenrir[2]["content"])

        primus = stage3.convert_cyber_reasoning({
            "messages": [
                {"role": "user", "content": "Analyze why unsafe YAML loading enables code execution."},
                {
                    "role": "assistant",
                    "reasoning_content": "yaml.load without SafeLoader instantiates arbitrary Python objects.",
                    "content": "Always use yaml.safe_load() instead of yaml.load() on untrusted input to prevent arbitrary code execution (CWE-502).",
                },
            ]
        })
        self.assertIsNotNone(primus)
        self.assertIn("<think>", primus[2]["content"])
        self.assertIn("yaml.safe_load()", primus[2]["content"])

        raw_diff = (
            "diff --git a/src/parser.c b/src/parser.c\n"
            "index 1111111..2222222 100644\n"
            "--- a/src/parser.c\n"
            "+++ b/src/parser.c\n"
            "@@ -10,5 +10,7 @@ int parse_len(char *buf, int n) {\n"
            "     if (buf == NULL) return -1;\n"
            "-    return buf[n];\n"
            "+    if (n < 0 || n >= MAX_BUF) return -1;\n"
            "+    return buf[n];\n"
            " }\n"
        )
        secbench = stage3.convert_secbench_vuln_patch({
            "project": "demo_c",
            "instance_id": "demo__cve-2025-0001",
            "target_vulnerability_type": "Out-of-bounds Read",
            "description": "Missing bounds check on index n in parse_len.",
            "fix_patches": [raw_diff],
        })
        self.assertIsNotNone(secbench)
        self.assertIn('"name": "Read"', secbench[2]["content"])
        self.assertIn('"name": "Edit"', secbench[4]["content"])
        self.assertIn("MAX_BUF", secbench[4]["content"])

        circl = stage3.convert_secbench_vuln_patch({
            "id": "PYSEC-2026-0001",
            "title": "Bounds check fix",
            "cwe": ["CWE-125"],
            "patches": [{
                "commit_message": "Add upper bound check in parse_len",
                "patch_text_b64": base64.b64encode(raw_diff.encode("utf-8")).decode("ascii"),
            }],
        })
        self.assertIsNotNone(circl)
        self.assertIn('"name": "Edit"', circl[4]["content"])

        primevul_stream = [
            {
                "idx": 1,
                "project": "openssl",
                "commit_id": "abc12345",
                "file_name": "ssl/s3_lib.c",
                "cwe": ["CWE-120"],
                "cve": "CVE-2024-0001",
                "commit_message": "Check buffer length before copy",
                "target": 1,
                "func": "int copy_pkt(char *dst, const char *src, int n) {\n    memcpy(dst, src, n);\n    return 0;\n}\n",
            },
            {
                "idx": 999,
                "project": "openssl",
                "commit_id": "abc12345",
                "file_name": "ssl/s3_lib.c",
                "cwe": ["CWE-120"],
                "cve": "CVE-2024-0001",
                "commit_message": "Check buffer length before copy",
                "target": 0,
                "func": "int copy_pkt(char *dst, const char *src, int n) {\n    if (n <= 0 || n > MAX_PKT) return -1;\n    memcpy(dst, src, n);\n    return 0;\n}\n",
            },
        ]
        paired = list(stage3._pair_primevul_rows(primevul_stream))
        self.assertEqual(len(paired), 1)
        pv_conv = stage3.convert_primevul_paired(paired[0])
        self.assertIsNotNone(pv_conv)
        self.assertIn('"name": "Read"', pv_conv[2]["content"])
        self.assertIn('"name": "Edit"', pv_conv[4]["content"])
        self.assertIn("CWE-120", pv_conv[4]["content"])

        sc_pairs = stage3.convert_securecode_appsec({
            "language": "Python",
            "framework": "Flask",
            "title": "SQL injection in user lookup",
            "cwe": "CWE-89",
            "owasp": "A03:2021 - Injection",
            "root_cause": "Untrusted username concatenated into SQL query.",
            "fix": "Use parameterized queries.",
            "vulnerable_code": "def get_user(db, name):\n    return db.execute(f\"SELECT * FROM users WHERE name='{name}'\").fetchone()\n",
            "secure_code": "def get_user(db, name):\n    return db.execute(\"SELECT * FROM users WHERE name=?\", (name,)).fetchone()\n",
        })
        self.assertIsNotNone(sc_pairs)
        self.assertIn('"name": "Edit"', sc_pairs[4]["content"])

        dpo_sec = stage3.convert_securecode_appsec({
            "question": "Write a JS function to safely escape HTML strings.",
            "chosen": "```javascript\nfunction esc(s) { return s.replace(/[&<>\"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c])); }\n```",
            "cwe": "CWE-79",
            "cwe_name": "cross-site scripting",
        })
        self.assertIsNotNone(dpo_sec)
        self.assertIn("CWE-79", dpo_sec[2]["content"])
        self.assertIn("esc", dpo_sec[2]["content"])

    def test_elite_coding_converters(self):
        self.assertIsNone(stage3.convert_rstar_coder({
            "question": "Solve sum",
            "response": "thinking",
            "code": "print(1)",
            "is_passed": False,
        }))
        rstar = stage3.convert_rstar_coder({
            "question": "Return the sum of an array of integers.",
            "response": "Use built-in sum for O(n) time.",
            "code": "def arr_sum(xs):\n    return sum(xs)",
            "verified": True,
            "is_passed": True,
        })
        self.assertIsNotNone(rstar)
        self.assertIn("<think>", rstar[2]["content"])
        self.assertIn("return sum(xs)", rstar[2]["content"])

        self.assertIsNone(stage3.convert_opencode_reasoning_v2({
            "question": "Sort list",
            "r1_generation": "Think",
            "solution": "sorted(x)",
            "judgement": "wrong",
        }))
        self.assertIsNone(stage3.convert_opencode_reasoning_v2({
            "question": "Sort list",
            "r1_generation": "Think",
            "solution": "sorted(x)",
            "pass_rate": 0.0,
        }))
        ocr2 = stage3.convert_opencode_reasoning_v2({
            "question": "Reverse a string in Python.",
            "r1_generation": "<think>\nSlice with step -1 takes O(n).\n</think>\n```python\ndef rev(s):\n    return s[::-1]\n```",
            "judgement": "right",
            "pass_rate": 1.0,
        })
        self.assertIsNotNone(ocr2)
        self.assertIn("<think>", ocr2[2]["content"])
        self.assertIn("s[::-1]", ocr2[2]["content"])

        self.assertIsNone(stage3.convert_codeforces_cots({
            "problem": "Find max",
            "generation": "<think>cutoff",
            "finish_reason": "length",
        }))
        self.assertIsNone(stage3.convert_codeforces_cots({
            "problem": "Find max",
            "generation": "<think>huge</think>ok",
            "finish_reason": "stop",
            "api_metadata": {"total_tokens": 9000},
        }))
        cf = stage3.convert_codeforces_cots({
            "finish_reason": "stop",
            "api_metadata": {"total_tokens": 900},
            "messages": [
                {"role": "user", "content": "Output binary notation of n."},
                {"role": "assistant", "content": "<think>\nUse bin(n)[2:].\n</think>\n```python\nprint(bin(int(input()))[2:])\n```"},
            ],
        })
        self.assertIsNotNone(cf)
        self.assertIn("bin(int(input()))", cf[2]["content"])

        self.assertIsNone(stage3.convert_kodcode({
            "question": "Max product",
            "r1_solution": "def f(): pass",
            "r1_correctness": False,
        }))
        kc = stage3.convert_kodcode({
            "question": "Return max product of two distinct integers in nums.",
            "r1_solution": "def max_product(nums):\n    nums.sort()\n    return max(nums[0]*nums[1], nums[-1]*nums[-2])",
            "test": "assert max_product([1, 5, 3, 7, 9]) == 63",
            "r1_correctness": True,
        })
        self.assertIsNotNone(kc)
        self.assertIn("max_product", kc[2]["content"])
        self.assertIn("assert max_product", kc[2]["content"])

        ts_patch = (
            "diff --git a/src/core/runner.ts b/src/core/runner.ts\n"
            "index 2872cf5..649a22a 100644\n"
            "--- a/src/core/runner.ts\n"
            "+++ b/src/core/runner.ts\n"
            "@@ -10,4 +10,5 @@ export async function runHook(fn: () => Promise<void>) {\n"
            "   try {\n"
            "     await fn();\n"
            "-  } catch (e) {}\n"
            "+  } catch (e) {\n"
            "+    throw e;\n"
            "+  }\n"
            " }\n"
        )
        swer = stage3.convert_swe_rebench({
            "repo": "elastic/synthetics",
            "language": "ts",
            "problem_statement": "Propagate errors from beforeAll and afterAll hooks instead of swallowing them.",
            "pr_description": "Rethrow caught hook error.",
            "patch": ts_patch,
            "FAIL_TO_PASS": ["run journey - failed on beforeAll"],
            "install_config": {"test_cmd": "npm test"},
        })
        self.assertIsNotNone(swer)
        self.assertIn('"name": "Read"', swer[2]["content"])
        self.assertIn('"name": "Edit"', swer[4]["content"])
        self.assertIn('"name": "Bash"', swer[6]["content"])
        self.assertIn(DEFAULT_CONTROL_TOKENS.tool_response_start, swer[7]["content"])

    def test_iter_hf_repos_chain_interleave_and_fallback(self):
        fake_data = {
            ("org/ds_a", None, "train"): [{"id": "a1"}, {"id": "a2"}],
            ("org/ds_b", None, "train"): [{"id": "b1"}, {"id": "b2"}],
            ("org/ds_fallback", None, "train"): [{"id": "f1"}],
        }

        def fake_load(repo, cfg=None, split="train", streaming=True, **kwargs):
            key = (repo, cfg, split)
            if key not in fake_data:
                raise RuntimeError("401 Unauthorized")
            return iter(fake_data[key])

        spec = {
            "name": "test_interleave",
            "interleave": True,
            "repos": [
                {"repo": "org/gated_fail", "config": None, "splits": ["train"]},
                {"repo": "org/ds_a", "config": None, "splits": ["train"]},
                {"repo": "org/ds_b", "config": None, "splits": ["train"]},
                {"repo": "org/ds_fallback", "config": None, "splits": ["train"], "fallback": True},
            ],
        }
        it, tag = stage3._iter_hf_repos_chain(spec, loader_fn=fake_load)
        items = list(it)
        self.assertEqual([x["id"] for x in items], ["a1", "b1", "a2", "b2"])
        self.assertNotIn("ds_fallback", tag)

    def test_build_stage3_dataset_mixed_backfill_and_offline(self):
        with tempfile.TemporaryDirectory() as td:
            traces_dir = Path(td) / "traces"
            traces_dir.mkdir()
            trace_row = {
                "messages": [
                    {"role": "system", "content": "You are a coding agent."},
                    {"role": "user", "content": "Check git status on Windows"},
                    {"role": "assistant", "content": '<tool_call>\n{"name": "Bash", "arguments": {"command": "git status"}}\n</tool_call>'},
                    {"role": "tool", "tool_call_id": "call_1", "content": "nothing to commit"},
                    {"role": "assistant", "content": "Working tree is clean."},
                ]
            }
            (traces_dir / "trace.jsonl").write_text(json.dumps(trace_row) + "\n", encoding="utf-8")

            custom = {
                "cyber_reasoning": [
                    {
                        "user": f"Explain how to mitigate SSRF vulnerability case {i} in web backends.",
                        "assistant": f"Validate URL schemes, resolve DNS once, and block RFC1918/link-local ranges before fetching case {i}.",
                    }
                    for i in range(25)
                ],
                "secbench_vuln_patch": [],
                "primevul_paired": [
                    {
                        "project": "libdemo",
                        "file_name": f"src/buf_{i}.c",
                        "cwe": ["CWE-120"],
                        "commit_message": f"Bound copy {i}",
                        "vuln_func": f"void f_{i}(char *d, const char *s, int n) {{\n    strcpy(d, s);\n}}\n",
                        "fixed_func": f"void f_{i}(char *d, const char *s, int n) {{\n    if (n > 0) strncpy(d, s, n - 1);\n}}\n",
                    }
                    for i in range(6)
                ],
                "securecode_appsec": [
                    {
                        "question": f"Write safe SQL query helper {i} in Python.",
                        "chosen": f"```python\ndef q_{i}(cur, uid):\n    return cur.execute('SELECT id FROM users WHERE id = ?', (uid,)).fetchone()\n```",
                        "cwe": "CWE-89",
                    }
                    for i in range(8)
                ],
                "rstar_coder": [
                    {
                        "question": f"Compute prefix sum array for task {i}.",
                        "response": f"Accumulate running total in O(n) for task {i}.",
                        "code": f"def pref_{i}(a):\n    s = 0\n    return [(s := s + x) for x in a]",
                        "is_passed": True,
                    }
                    for i in range(12)
                ],
                "opencode_reasoning_2": [
                    {
                        "question": f"Binary search target in sorted array {i}.",
                        "r1_generation": f"<think>\nStandard binary search in O(log n) for case {i}.\n</think>\n```python\nimport bisect\ndef find_{i}(a, x):\n    idx = bisect.bisect_left(a, x)\n    return idx if idx < len(a) and a[idx] == x else -1\n```",
                        "judgement": "right",
                        "pass_rate": 1.0,
                    }
                    for i in range(12)
                ],
                "codeforces_cots": [
                    {
                        "finish_reason": "stop",
                        "api_metadata": {"total_tokens": 400},
                        "messages": [
                            {"role": "user", "content": f"Solve parity problem {i}."},
                            {"role": "assistant", "content": f"<think>\nCheck n % 2 for {i}.\n</think>\n```python\nprint('YES' if int(input()) % 2 == 0 else 'NO')\n```"},
                        ],
                    }
                    for i in range(10)
                ],
                "kodcode_r1": [
                    {
                        "question": f"Implement unique element counter {i}.",
                        "r1_solution": f"def count_unique_{i}(xs):\n    return len(set(xs))",
                        "r1_correctness": True,
                    }
                    for i in range(10)
                ],
                "swe_rebench": [
                    {
                        "repo": "org/app",
                        "language": "py",
                        "problem_statement": f"Fix off-by-one bug in page_{i}.",
                        "patch": (
                            f"diff --git a/src/page_{i}.py b/src/page_{i}.py\n"
                            f"--- a/src/page_{i}.py\n"
                            f"+++ b/src/page_{i}.py\n"
                            "@@ -1,3 +1,3 @@\n"
                            f" def page_{i}(n):\n"
                            "-    return n + 1\n"
                            "+    return max(0, n)\n"
                        ),
                    }
                    for i in range(8)
                ],
                "swe_smith": [
                    {"resolved": True, "messages": [{"role": "user", "content": f"Fix bug {i} in repo"}, {"role": "assistant", "content": f"Fixed bug {i} cleanly and verified tests."}]}
                    for i in range(8)
                ],
                "swe_gym_openhands": [
                    {"resolved": True, "messages": [{"role": "user", "content": f"Debug service {i}"}, {"role": "assistant", "content": f"Resolved service {i} test failure."}]}
                    for i in range(6)
                ],
                "nemotron_terminal": [
                    {
                        "instruction": f"Check shell status {i}",
                        "commands": [{"command": f"echo ok_{i}", "output": f"ok_{i}"}],
                        "final_answer": f"Printed ok_{i}.",
                    }
                    for i in range(6)
                ],
                "xlam_60k": [
                    {
                        "query": f"Lookup order {i}",
                        "tools": [{"name": "get_order", "description": "Get order", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}],
                        "answers": [{"name": "get_order", "arguments": {"id": i}}],
                    }
                    for i in range(4)
                ],
                "glaive_fc_v2": [
                    {
                        "system": 'SYSTEM: Tools:\n{"name": "ping", "description": "Ping host", "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}}',
                        "chat": f"USER: What is DNS record type {i}?\nASSISTANT: DNS maps domain names to records such as A, AAAA, and CNAME ({i}).",
                    }
                    for i in range(4)
                ],
                "commitpackft": [
                    {
                        "old_file": f"src/util_{i}.py",
                        "old_contents": f"def scale_{i}(x):\n    return x + 1\n\ndef id_{i}(x):\n    return x\n",
                        "new_contents": f"def scale_{i}(x):\n    return x * 2\n\ndef id_{i}(x):\n    return x\n",
                        "subject": f"Fix scale_{i} multiplier",
                    }
                    for i in range(4)
                ],
            }

            out_dir = Path(td) / "stage3_mixed"
            manifest = stage3.build_stage3_dataset(
                out_dir=out_dir,
                total=60,
                val_ratio=0.1,
                max_seq_len=4096,
                custom_traces=[str(traces_dir)],
                offline=False,
                custom_iterables=custom,
            )
            self.assertEqual(manifest["stage"], 3)
            self.assertEqual(manifest["total"], 60)
            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "val.jsonl").exists())
            self.assertIn("cybersecurity", manifest["bucket_counts"])
            self.assertIn("elite_coding", manifest["bucket_counts"])
            self.assertIn("agentic_replay", manifest["bucket_counts"])
            self.assertGreaterEqual(manifest["bucket_ratios"]["cybersecurity"], 0.25)
            self.assertGreaterEqual(manifest["bucket_ratios"]["elite_coding"], 0.35)
            self.assertGreaterEqual(manifest["bucket_ratios"]["agentic_replay"], 0.15)
            all_text = (out_dir / "train.jsonl").read_text(encoding="utf-8") + (out_dir / "val.jsonl").read_text(encoding="utf-8")
            self.assertIn("custom_harness_traces", all_text)
            self.assertNotIn('"name": "EnterPlanMode"', all_text)

            out_off = Path(td) / "stage3_offline"
            m_off = stage3.build_stage3_dataset(out_dir=out_off, total=25, val_ratio=0.1, max_seq_len=4096, offline=True)
            self.assertEqual(m_off["total"], 25)
            self.assertEqual(set(m_off["bucket_counts"].keys()), {"cybersecurity", "elite_coding", "agentic_replay"})

    def test_stage3_colab_notebook_valid(self):
        nb_path = ROOT / "notebooks" / "colab_train_stage3.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        cell0 = "".join(code_cells[0]["source"])
        cell1 = "".join(code_cells[1]["source"])
        cell2 = "".join(code_cells[2]["source"])
        cell3 = "".join(code_cells[3]["source"])
        self.assertIn('DATASET_TIER = "deep"', cell0)
        self.assertIn("DATASET_TOTAL = 60000", cell0)
        self.assertIn('LEARNING_RATE = "7e-6"', cell0)
        self.assertIn("rahimi989012/qwen3-4b-coding-agent-stage2", cell0)
        self.assertIn("rahimi989012/qwen3-4b-coding-agent-stage3", cell0)
        self.assertIn("build_agent_stage3.py", cell1)
        self.assertIn("!python -u", cell2)
        self.assertIn("--save-every 150", cell2)
        self.assertIn("--eval-every 150", cell2)
        self.assertIn("--z-loss-weight", cell2)
        self.assertIn("merge_checkpoints", cell3)
        self.assertIn("export_to_hf", cell3)
        for nb_name in ("colab_train.ipynb", "colab_train_stage2.ipynb", "colab_train_stage3.ipynb"):
            nb_txt = (ROOT / "notebooks" / nb_name).read_text(encoding="utf-8")
            self.assertIn("tokenizers>=0.20,<1.0", nb_txt)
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

    def test_qwen_tokenizer_lazy_imports_and_v1_compile_compat(self):
        from gptmodel.tokenization.tokenizer import QwenTokenizer

        tok_src = (ROOT / "src" / "gptmodel" / "tokenization" / "tokenizer.py").read_text(encoding="utf-8")
        tree = ast.parse(tok_src)
        top_imports = [
            node.module
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module
        ]
        self.assertNotIn("tokenizers.pre_tokenizers", top_imports)
        self.assertNotIn("tokenizers.decoders", top_imports)
        self.assertNotIn("tokenizers.models", top_imports)

        class FakeAdded:
            def __init__(self, content):
                self.content = content

        class FakeEnc:
            def __init__(self, ids):
                self.ids = ids

        class FakeCompiled:
            def __init__(self, vocab):
                self._vocab = dict(vocab)
                self._inv = {v: k for k, v in self._vocab.items()}

            def get_added_tokens_decoder(self):
                return {v: FakeAdded(k) for k, v in self._vocab.items() if k.startswith("<")}

            def get_vocab(self, with_added_tokens=True):
                return dict(self._vocab)

            def get_vocab_size(self, with_added_tokens=True):
                return len(self._vocab)

            def token_to_id(self, s):
                return self._vocab.get(s)

            def id_to_token(self, i):
                return self._inv.get(i)

            def encode(self, text, add_special_tokens=False):
                return FakeEnc([self._vocab.get(text, 0)])

            def decode(self, ids, skip_special_tokens=False):
                return "".join(self._inv.get(i, "") for i in ids)

        class FakeEditableV1:
            def __init__(self):
                self._vocab = {
                    DEFAULT_CONTROL_TOKENS.endoftext: 0,
                    DEFAULT_CONTROL_TOKENS.im_start: 1,
                    DEFAULT_CONTROL_TOKENS.im_end: 2,
                    "hello": 3,
                }
                self.compile_calls = 0

            def add_special_tokens(self, tokens):
                for t in tokens:
                    s = t.content if hasattr(t, "content") else str(t)
                    if s not in self._vocab:
                        self._vocab[s] = len(self._vocab)
                return len(tokens)

            def compile(self):
                self.compile_calls += 1
                return FakeCompiled(self._vocab)

        editable = FakeEditableV1()
        compiled = QwenTokenizer._ensure_control_tokens(editable, DEFAULT_CONTROL_TOKENS, register_atomic=True)
        tok = QwenTokenizer(compiled)
        self.assertGreaterEqual(editable.compile_calls, 2)
        self.assertEqual(tok.encode("hello"), [3])
        self.assertEqual(tok.decode([3]), "hello")
        self.assertEqual(tok.tool_call_start_id, editable._vocab[DEFAULT_CONTROL_TOKENS.tool_call_start])


if __name__ == "__main__":
    unittest.main()
