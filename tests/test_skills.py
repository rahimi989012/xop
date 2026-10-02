import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.agent import CodingAgent
from myagent.models import FakeProvider
from myagent.skills import SkillLoader


def _make_skill(root, name, description, instructions):
    d = Path(root) / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"# {name}\n{description}\n\n{instructions}\n")


def test_list_and_load():
    tmp = Path(tempfile.mkdtemp())
    try:
        _make_skill(tmp, "python", "Python helpers", "Use pytest for tests. Prefer type hints.")
        _make_skill(tmp, "empty_dir", "", "")
        (tmp / "empty_dir" / "SKILL.md").unlink()
        loader = SkillLoader(tmp)
        assert loader.list() == ["python"]
        skill = loader.load("python")
        assert skill.description == "Python helpers"
        assert "pytest" in skill.instructions
    finally:
        shutil.rmtree(tmp)


def test_relevant_ranks_by_keyword_overlap():
    tmp = Path(tempfile.mkdtemp())
    try:
        _make_skill(tmp, "python", "Python conventions", "python pytest type hints black formatting")
        _make_skill(tmp, "git", "Git conventions", "git commit rebase branch conventional commits")
        loader = SkillLoader(tmp)
        hits = loader.relevant("please run pytest on this python module")
        assert [s.name for s in hits] == ["python"]
        hits2 = loader.relevant("prepare a git commit with a good message")
        assert [s.name for s in hits2] == ["git"]
    finally:
        shutil.rmtree(tmp)


def test_skill_instructions_reach_the_prompt():
    tmp = Path(tempfile.mkdtemp())
    try:
        skills_dir = tmp / "skills"
        _make_skill(skills_dir, "python", "Python conventions", "MARKER_SKILL_77123 use pytest")
        loader = SkillLoader(skills_dir)
        seen_prompts = []

        class RecordingProvider(FakeProvider):
            def generate(self, prompt):
                seen_prompts.append(prompt)
                return super().generate(prompt)

        script = ["plan", json.dumps({"type": "final", "content": "done"})]
        agent = CodingAgent(workspace=tmp, model=RecordingProvider(script), skill_loader=loader)
        agent.run("write a python test with pytest")
        assert any("MARKER_SKILL_77123" in p for p in seen_prompts)
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_list_and_load()
    test_relevant_ranks_by_keyword_overlap()
    test_skill_instructions_reach_the_prompt()
    print("all tests passed")
