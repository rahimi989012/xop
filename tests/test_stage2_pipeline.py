import ast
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

import build_agent_stage2 as stage2
from gptmodel.tokenization.control_tokens import DEFAULT_CONTROL_TOKENS


class TestStage2Pipeline(unittest.TestCase):
    def test_stage2_converters(self):
        oh_bad = stage2.convert_swe_gym_openhands({
            "resolved": False,
            "messages": [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "done"}],
        })
        self.assertIsNone(oh_bad)

        oh_ok = stage2.convert_swe_gym_openhands({
            "resolved": True,
            "exit_status": "submitted",
            "messages": [
                {"role": "user", "content": "Fix failing parser test"},
                {
                    "role": "assistant",
                    "reasoning_content": "Inspect test first.",
                    "tool_calls": [{"function": {"name": "Bash", "arguments": '{"command": "pytest tests/test_p.py"}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "1 passed"},
                {"role": "assistant", "content": "All tests pass."},
            ],
        })
        self.assertIsNotNone(oh_ok)
        self.assertIn("<think>", oh_ok[1]["content"])
        self.assertIn("<tool_call>", oh_ok[1]["content"])
        self.assertIn(DEFAULT_CONTROL_TOKENS.tool_response_start, oh_ok[2]["content"])

        term = stage2.convert_nemotron_terminal({
            "instruction": "Check disk usage and python version",
            "commands": [
                {"thought": "Check python first.", "command": "python3 --version", "output": "Python 3.12.4"},
                {"command": "df -h", "output": "/dev/sda1 50G 10G 40G 20% /"},
            ],
            "final_answer": "Python 3.12.4 is installed and 40G disk is free.",
        })
        self.assertIsNotNone(term)
        self.assertIn("# Available functions (JSON):", term[0]["content"])
        self.assertIn('"name": "Bash"', term[2]["content"])

        glaive_tool = stage2.convert_glaive_fc_v2({
            "system": 'SYSTEM: You are helpful with access to:\n{"name": "get_stock", "description": "Get price", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}}',
            "chat": 'USER: What is AAPL stock price?\nASSISTANT: <functioncall> {"name": "get_stock", "arguments": {"symbol": "AAPL"}} </functioncall> <|endoftext|>\nFUNCTION RESPONSE: {"price": 215.5}\nASSISTANT: AAPL is trading at $215.50. <|endoftext|>',
        })
        self.assertIsNotNone(glaive_tool)
        self.assertIn('"name": "get_stock"', glaive_tool[2]["content"])
        self.assertIn("$215.50", glaive_tool[-1]["content"])

        glaive_abstain = stage2.convert_glaive_fc_v2({
            "system": 'SYSTEM: You are helpful with access to:\n{"name": "get_stock", "description": "Get price", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}}}',
            "chat": "USER: What is a stock split?\nASSISTANT: A stock split divides existing shares into multiple shares without changing total market cap. <|endoftext|>",
        })
        self.assertIsNotNone(glaive_abstain)
        self.assertIn("# Available functions (JSON):", glaive_abstain[0]["content"])
        self.assertNotIn("<tool_call>", glaive_abstain[-1]["content"])

        cp = stage2.convert_commitpackft({
            "old_file": "src/math_utils.py",
            "old_contents": "def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n",
            "new_contents": "def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n    return a * b\n\ndef sub(a, b):\n    return a - b\n",
            "subject": "Fix multiply to use multiplication instead of addition",
        })
        self.assertIsNotNone(cp)
        self.assertIn('"name": "Read"', cp[2]["content"])
        self.assertIn('"name": "Edit"', cp[4]["content"])
        self.assertIn("return a * b", cp[4]["content"])

    def test_build_stage2_custom_traces_and_mixed_iterables(self):
        with tempfile.TemporaryDirectory() as td:
            traces_dir = Path(td) / "traces"
            traces_dir.mkdir()
            trace_row = {
                "messages": [
                    {"role": "system", "content": "You are a coding agent."},
                    {"role": "user", "content": "Check git branch on Windows"},
                    {"role": "assistant", "content": '<tool_call>\n{"name": "Bash", "arguments": {"command": "git branch --show-current"}}\n</tool_call>'},
                    {"role": "tool", "tool_call_id": "call_1", "content": "agent-harness-v2"},
                    {"role": "assistant", "content": "You are on branch `agent-harness-v2`."},
                ]
            }
            (traces_dir / "session1.jsonl").write_text(json.dumps(trace_row) + "\n", encoding="utf-8")

            custom = {
                "swe_smith": [
                    {"resolved": True, "messages": [{"role": "user", "content": f"Fix repo issue number {i} in module"}, {"role": "assistant", "content": f"Patched issue {i} and verified tests pass."}]}
                    for i in range(10)
                ],
                "swe_gym_openhands": [
                    {"resolved": True, "messages": [{"role": "user", "content": f"Debug failing test suite {i}"}, {"role": "assistant", "content": f"Resolved test suite {i} cleanly."}]}
                    for i in range(6)
                ],
                "nemotron_terminal": [
                    {
                        "instruction": f"Check shell environment task {i}",
                        "commands": [{"command": f"echo task_{i}", "output": f"task_{i}"}],
                        "final_answer": f"Printed task_{i}.",
                    }
                    for i in range(6)
                ],
                "xlam_60k": [
                    {
                        "query": f"Fetch records for user id {i} and profile {i}",
                        "tools": [{"name": "get_user", "description": "Fetch user", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}],
                        "answers": [{"name": "get_user", "arguments": {"id": i}}, {"name": "get_user", "arguments": {"id": i + 1}}],
                    }
                    for i in range(4)
                ],
                "glaive_fc_v2": [
                    {
                        "system": 'SYSTEM: Tools:\n{"name": "calc", "description": "Math", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}',
                        "chat": f"USER: Explain concept number {i} in Python.\nASSISTANT: Concept {i} is a core language feature.",
                    }
                    for i in range(4)
                ],
                "commitpackft": [
                    {
                        "old_file": f"src/mod_{i}.py",
                        "old_contents": f"VAL = {i}\n\ndef compute(x):\n    return x + {i}\n\ndef helper():\n    return VAL\n",
                        "new_contents": f"VAL = {i}\n\ndef compute(x):\n    return x * {i + 2}\n\ndef helper():\n    return VAL\n",
                        "subject": f"Update compute formula in mod_{i}",
                    }
                    for i in range(4)
                ],
            }

            out_dir = Path(td) / "stage2_out"
            manifest = stage2.build_stage2_dataset(
                out_dir=out_dir,
                total=30,
                val_ratio=0.1,
                max_seq_len=4096,
                custom_traces=[str(traces_dir)],
                offline=False,
                custom_iterables=custom,
            )
            self.assertEqual(manifest["stage"], 2)
            self.assertEqual(manifest["total"], 30)
            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "val.jsonl").exists())
            all_text = (out_dir / "train.jsonl").read_text(encoding="utf-8") + (out_dir / "val.jsonl").read_text(encoding="utf-8")
            self.assertIn("custom_harness_traces", all_text)
            self.assertNotIn('"name": "EnterPlanMode"', all_text)

    def test_stage2_colab_notebook_valid(self):
        nb_path = ROOT / "notebooks" / "colab_train_stage2.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        self.assertIn("build_agent_stage2.py", "".join(code_cells[1]["source"]))
        self.assertIn("!python -u", "".join(code_cells[2]["source"]))
        self.assertIn("rahimi989012/qwen3-4b-coding-agent", "".join(code_cells[0]["source"]))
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
