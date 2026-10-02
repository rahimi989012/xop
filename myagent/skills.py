from pathlib import Path


class Skill:
    def __init__(self, name, description, instructions):
        self.name = name
        self.description = description
        self.instructions = instructions


class SkillLoader:
    def __init__(self, skills_dir):
        self.skills_dir = Path(skills_dir)

    def list(self):
        if not self.skills_dir.exists():
            return []
        return sorted(p.name for p in self.skills_dir.iterdir() if p.is_dir() and (p / "SKILL.md").exists())

    def load(self, name):
        f = self.skills_dir / name / "SKILL.md"
        if not f.exists():
            raise FileNotFoundError(f"no SKILL.md for skill {name!r}")
        text = f.read_text()
        description = ""
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                description = stripped
                break
        return Skill(name=name, description=description, instructions=text)

    def relevant(self, task, limit=2):
        task_words = set(task.lower().split())
        scored = []
        for name in self.list():
            skill = self.load(name)
            skill_words = set(skill.instructions.lower().split())
            overlap = len(task_words & skill_words)
            if overlap:
                scored.append((overlap, skill))
        scored.sort(key=lambda pair: -pair[0])
        return [skill for _, skill in scored[:limit]]
