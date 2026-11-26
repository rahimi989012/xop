import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.context import PromptCompressor
from myagent.memory import (
    CoreMemoryManager,
    EpisodicSemanticMemory,
    SleepTimeConsolidator,
    TemporalMemoryGraph,
)
from myagent.models import FakeProvider
from myagent.retrieval import HippoRAGRetriever
from myagent.tools import default_tools


def test_20_prompt_compressor():
    pc = PromptCompressor(target_ratio=0.4)
    text = (
        "Intro noise line 1 nothing important here.\n"
        "Intro noise line 2 more filler words padding.\n"
        "def calculate_tax(income):\n"
        "    return income * 0.25\n"
        "Traceback Error: Division by zero\n"
        "Another redundant footer paragraph repeated filler.\n"
    )
    comp = pc.compress(text, max_chars=120)
    assert "def calculate_tax" in comp
    assert "Error" in comp
    assert len(comp) < len(text)


def test_24_temporal_memory_graph():
    tmp = Path(tempfile.mkdtemp())
    try:
        tg = TemporalMemoryGraph(tmp)
        tg.assert_fact("auth.py", "uses_algorithm", "HS256", source_task="t1", timestamp=100.0)
        tg.assert_fact("auth.py", "uses_algorithm", "Ed25519", source_task="t2", timestamp=200.0)

        cur = tg.query_current(subject="auth.py", relation="uses_algorithm")
        assert len(cur) == 1 and cur[0]["object"] == "Ed25519"

        past = tg.query_current(subject="auth.py", relation="uses_algorithm", as_of=150.0)
        assert len(past) == 1 and past[0]["object"] == "HS256"

        hist = tg.history_of("auth.py", relation="uses_algorithm")
        assert len(hist) == 2
    finally:
        shutil.rmtree(tmp)


def test_25_hipporag_ppr():
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "entry.py").write_text("from mid import dispatch_request\ndef handle():\n    return dispatch_request()\n")
        (tmp / "mid.py").write_text("from leaf import validate_signature\ndef dispatch_request():\n    return validate_signature()\n")
        (tmp / "leaf.py").write_text("def validate_signature():\n    return True\n")
        (tmp / "unrelated.py").write_text("def draw_circle():\n    return 3.14\n")

        ret = HippoRAGRetriever(tmp)
        hits = ret.query("handle", top_k=4, use_ppr=True)
        paths = [h["path"] for h in hits]
        assert "entry.py" in paths
        assert "mid.py" in paths
        assert paths.index("mid.py") < paths.index("unrelated.py") if "unrelated.py" in paths else True
    finally:
        shutil.rmtree(tmp)


def test_26_27_28_memory_tools_and_sleep_consolidator():
    tmp = Path(tempfile.mkdtemp())
    try:
        cm = CoreMemoryManager(tmp)
        tools = default_tools(tmp, memory_manager=cm, use_ppr=True)
        assert "core_memory_edit" in tools.names()
        assert "archival_memory_insert" in tools.names()
        assert "archival_memory_search" in tools.names()

        script = [
            "1. save core memory\n2. edit file\n3. finish",
            json.dumps({"type": "tool", "tool": "core_memory_edit", "arguments": {"label": "project", "content": "Always run pytest"}}),
            json.dumps({"type": "tool", "tool": "archival_memory_insert", "arguments": {"content": "OAuth bug fixed in auth.py", "tags": ["auth"]}}),
            json.dumps({"type": "tool", "tool": "write_file", "arguments": {"path": "app.py", "content": "x = 1\n"}}),
            json.dumps({"type": "final", "content": "all done"}),
        ]
        agent = CodingAgent(workspace=tmp, model=FakeProvider(script), use_memory_systems=True, core_memory=cm, tools=tools)
        state = agent.run("build app.py with memory")
        assert state.status == "done"
        agent.sleep_consolidator.join(timeout=3.0)

        assert "Always run pytest" in cm.read_block("project")
        found = cm.archival_search("OAuth auth")
        assert len(found) >= 1

        facts = agent.temporal_graph.query_current(subject="app.py")
        assert len(facts) == 1
        assert len(agent.episodic_memory.notes) >= 1

        ep = EpisodicSemanticMemory(tmp)
        res1 = ep.add_or_update("Use bfloat16 for Qwen fine-tuning on RTX 4070", mem_type="semantic")
        res2 = ep.add_or_update("Use bfloat16 for Qwen fine-tuning on RTX 4070 GPU", mem_type="semantic")
        assert res1["action"] == "ADD" and res2["action"] == "UPDATE"
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_20_prompt_compressor()
    test_24_temporal_memory_graph()
    test_25_hipporag_ppr()
    test_26_27_28_memory_tools_and_sleep_consolidator()
    print("all agent 2026 memory tests passed")
