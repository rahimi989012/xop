import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.ast_tools import AstManager
from myagent.lsp import BuiltinLspServer, LspClient
from myagent.models import FakeProvider
from myagent.retrieval import CodeGraphRetriever
from myagent.roles import MctsAgentOrchestrator
from myagent.sandbox import MicroVmSandbox, WindowsJobObjectExecutor
from myagent.tools import AstRefactorTool, CodeIndexTool, LspTool


def test_lsp():
    tmp = Path(tempfile.mkdtemp())
    try:
        sample = tmp / "example.py"
        sample.write_text("def hello_world():\n    return 'hello'\n\nclass Foo:\n    pass\n")

        client = LspClient(root_path=str(tmp))
        client.initialize()
        symbols = client.document_symbols("example.py")
        names = [s["name"] for s in symbols]
        assert "hello_world" in names
        assert "Foo" in names

        diags = client.diagnostics("example.py")
        assert len(diags) == 0

        bad = tmp / "bad.py"
        bad.write_text("def broken(:\n    pass\n")
        bad_diags = client.diagnostics("bad.py")
        assert len(bad_diags) > 0

        tool = LspTool(workspace=tmp, lsp_client=client)
        sym_res = tool.execute(action="symbols", path="example.py")
        assert len(sym_res) >= 2
    finally:
        shutil.rmtree(tmp)


def test_ast_tools():
    code = "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n"
    fn = AstManager.find_function(code, "add")
    assert "return a + b" in fn

    replaced = AstManager.replace_function(code, "add", "def add(a, b):\n    return (a + b) * 2")
    assert "(a + b) * 2" in replaced
    assert "def sub" in replaced

    renamed = AstManager.rename_identifier(code, "add", "sum_two")
    assert "sum_two" in renamed

    ok, _ = AstManager.validate_python(code)
    assert ok is True

    c_code = "void compute() {\n    int x = 1;\n}\n"
    c_rep = AstManager.structural_block_replace(c_code, r"void compute\(\)", "void compute() {\n    int x = 2;\n}")
    assert "int x = 2;" in c_rep

    tmp = Path(tempfile.mkdtemp())
    try:
        f = tmp / "test.py"
        f.write_text(code)
        tool = AstRefactorTool(tmp)
        res = tool.execute(action="find_function", path="test.py", name="add")
        assert res["status"] == "found"
    finally:
        shutil.rmtree(tmp)


def test_code_graph_retrieval():
    tmp = Path(tempfile.mkdtemp())
    try:
        f1 = tmp / "math_ops.py"
        f1.write_text("def calculate_total(prices):\n    return sum(prices)\n")
        f2 = tmp / "main.py"
        f2.write_text("from math_ops import calculate_total\ndef run():\n    return calculate_total([1, 2])\n")

        retriever = CodeGraphRetriever(tmp)
        results = retriever.query("calculate_total")
        assert len(results) > 0
        paths = [r["path"] for r in results]
        assert "math_ops.py" in paths or "main.py" in paths

        tool = CodeIndexTool(tmp)
        tool_results = tool.execute(query="calculate_total")
        assert len(tool_results) > 0
    finally:
        shutil.rmtree(tmp)


def test_windows_job_object_and_microvm():
    executor = WindowsJobObjectExecutor()
    assert executor.available() in (True, False)

    microvm = MicroVmSandbox()
    assert microvm.available() in (True, False)


def test_mcts_orchestrator():
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "code.py").write_text("x = 1\n")
        script = [
            "1. check code.py\n2. finish",
            '{"type": "tool", "tool": "read_file", "arguments": {"path": "code.py"}}',
            '{"type": "final", "content": "Done"}',
        ]
        provider = FakeProvider(script)
        orch = MctsAgentOrchestrator(tmp, provider, max_simulations=1)
        state = orch.run("Check code.py")
        assert state.status == "done"
    finally:
        shutil.rmtree(tmp)


def test_think_token_in_decide():
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "code.py").write_text("x = 1\n")
        script = [
            "1. plan",
            '<think>I should inspect the file first.</think>{"type": "final", "content": "Complete"}',
        ]
        provider = FakeProvider(script)
        agent = CodingAgent(tmp, provider)
        state = agent.run("Do something")
        assert state.status == "done"
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_lsp()
    test_ast_tools()
    test_code_graph_retrieval()
    test_windows_job_object_and_microvm()
    test_mcts_orchestrator()
    test_think_token_in_decide()
    print("all agent new tech tests passed")

