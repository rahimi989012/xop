import contextlib
import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path


def _tokens(text):
    return [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(text)) if len(t) > 1]


def _jaccard_or_cos(q_toks, d_toks):
    if not q_toks or not d_toks:
        return 0.0
    qc = Counter(q_toks)
    dc = Counter(d_toks)
    common = set(qc) & set(dc)
    if not common:
        return 0.0
    dot = sum(qc[k] * dc[k] for k in common)
    nq = math.sqrt(sum(v * v for v in qc.values()))
    nd = math.sqrt(sum(v * v for v in dc.values()))
    return dot / (nq * nd) if nq > 0 and nd > 0 else 0.0


class TemporalMemoryGraph:
    def __init__(self, workspace, db_name="temporal_graph.db"):
        self.dir = Path(workspace) / ".myagent"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / db_name
        self._init_db()

    def _connect(self):
        return contextlib.closing(sqlite3.connect(str(self.db_path)))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS facts ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "subject TEXT NOT NULL, "
                "relation TEXT NOT NULL, "
                "object TEXT NOT NULL, "
                "valid_from REAL NOT NULL, "
                "valid_to REAL, "
                "source_task TEXT DEFAULT '', "
                "confidence REAL DEFAULT 1.0)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sr ON facts(subject, relation)")
            conn.commit()

    def assert_fact(self, subject, relation, obj, source_task="", confidence=1.0, timestamp=None):
        now = float(timestamp if timestamp is not None else time.time())
        with self._connect() as conn:
            conn.execute(
                "UPDATE facts SET valid_to = ? WHERE subject = ? AND relation = ? AND object != ? AND valid_to IS NULL",
                (now, subject, relation, obj),
            )
            cur = conn.execute(
                "SELECT id FROM facts WHERE subject = ? AND relation = ? AND object = ? AND valid_to IS NULL",
                (subject, relation, obj),
            ).fetchone()
            if cur is None:
                conn.execute(
                    "INSERT INTO facts(subject, relation, object, valid_from, valid_to, source_task, confidence) "
                    "VALUES (?, ?, ?, ?, NULL, ?, ?)",
                    (subject, relation, obj, now, source_task, float(confidence)),
                )
            conn.commit()

    def invalidate_fact(self, subject, relation, obj=None, timestamp=None):
        now = float(timestamp if timestamp is not None else time.time())
        with self._connect() as conn:
            if obj is not None:
                conn.execute(
                    "UPDATE facts SET valid_to = ? WHERE subject = ? AND relation = ? AND object = ? AND valid_to IS NULL",
                    (now, subject, relation, obj),
                )
            else:
                conn.execute(
                    "UPDATE facts SET valid_to = ? WHERE subject = ? AND relation = ? AND valid_to IS NULL",
                    (now, subject, relation),
                )
            conn.commit()

    def query_current(self, subject=None, relation=None, as_of=None):
        with self._connect() as conn:
            clauses = []
            params = []
            if subject is not None:
                clauses.append("subject = ?")
                params.append(subject)
            if relation is not None:
                clauses.append("relation = ?")
                params.append(relation)
            if as_of is None:
                clauses.append("valid_to IS NULL")
            else:
                clauses.append("valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)")
                params.extend([float(as_of), float(as_of)])
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            rows = conn.execute(
                f"SELECT subject, relation, object, valid_from, valid_to, source_task, confidence FROM facts{where} ORDER BY valid_from DESC",
                params,
            ).fetchall()
        return [
            {
                "subject": r[0],
                "relation": r[1],
                "object": r[2],
                "valid_from": r[3],
                "valid_to": r[4],
                "source_task": r[5],
                "confidence": r[6],
            }
            for r in rows
        ]

    def history_of(self, subject, relation=None):
        with self._connect() as conn:
            if relation is not None:
                rows = conn.execute(
                    "SELECT subject, relation, object, valid_from, valid_to, source_task FROM facts WHERE subject = ? AND relation = ? ORDER BY valid_from ASC",
                    (subject, relation),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT subject, relation, object, valid_from, valid_to, source_task FROM facts WHERE subject = ? ORDER BY valid_from ASC",
                    (subject,),
                ).fetchall()
        return [
            {"subject": r[0], "relation": r[1], "object": r[2], "valid_from": r[3], "valid_to": r[4], "source_task": r[5]}
            for r in rows
        ]

    def render_summary(self, query_text=None, limit=10):
        facts = self.query_current()
        if not facts:
            return ""
        if query_text:
            qt = _tokens(query_text)
            scored = sorted(
                facts,
                key=lambda f: _jaccard_or_cos(qt, _tokens(f"{f['subject']} {f['relation']} {f['object']}")),
                reverse=True,
            )
            facts = scored[:limit]
        else:
            facts = facts[:limit]
        return "\n".join(f"- {f['subject']} {f['relation']} {f['object']}" for f in facts)


class EpisodicSemanticMemory:
    def __init__(self, workspace, store_name="mem_store.json"):
        self.dir = Path(workspace) / ".myagent"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / store_name
        self.notes = self._load()

    def _load(self):
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save(self):
        self.path.write_text(json.dumps(self.notes, indent=1), encoding="utf-8")

    def add_or_update(self, content, mem_type="semantic", tags=None, source="", dedup_threshold=0.78):
        content = content.strip()
        if not content:
            return None
        new_toks = _tokens(content)
        tags = list(tags or [])
        now = time.time()

        best_idx = None
        best_sim = 0.0
        for idx, note in enumerate(self.notes):
            if note.get("type") != mem_type:
                continue
            sim = _jaccard_or_cos(new_toks, _tokens(note["content"]))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx is not None and best_sim >= dedup_threshold:
            existing = self.notes[best_idx]
            existing["content"] = content
            existing["updated_at"] = now
            existing["tags"] = sorted(set(existing.get("tags", [])) | set(tags))
            if source:
                existing["source"] = source
            self._save()
            return {"action": "UPDATE", "id": existing["id"]}

        note_id = f"mem_{len(self.notes) + 1}_{int(now * 1000) % 100000}"
        links = []
        for note in self.notes:
            if _jaccard_or_cos(new_toks, _tokens(note["content"])) >= 0.25:
                links.append(note["id"])
                note.setdefault("links", [])
                if note_id not in note["links"]:
                    note["links"].append(note_id)

        entry = {
            "id": note_id,
            "type": mem_type,
            "content": content,
            "tags": tags,
            "source": source,
            "links": links,
            "created_at": now,
            "updated_at": now,
        }
        self.notes.append(entry)
        self._save()
        return {"action": "ADD", "id": note_id}

    def delete(self, note_id):
        before = len(self.notes)
        self.notes = [n for n in self.notes if n["id"] != note_id]
        for n in self.notes:
            if "links" in n and note_id in n["links"]:
                n["links"] = [l for l in n["links"] if l != note_id]
        if len(self.notes) != before:
            self._save()
            return True
        return False

    def search(self, query_text, mem_type=None, top_k=5, expand_links=True):
        qt = _tokens(query_text)
        if not qt or not self.notes:
            return []
        by_id = {n["id"]: n for n in self.notes}
        scored = []
        for note in self.notes:
            if mem_type is not None and note.get("type") != mem_type:
                continue
            sc = _jaccard_or_cos(qt, _tokens(note["content"] + " " + " ".join(note.get("tags", []))))
            if sc > 0:
                scored.append((sc, note))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = [dict(n, score=round(sc, 4)) for sc, n in scored[:top_k]]
        if expand_links and out:
            seen = {n["id"] for n in out}
            for item in list(out):
                for lid in item.get("links", [])[:2]:
                    if lid in by_id and lid not in seen and len(out) < top_k + 2:
                        seen.add(lid)
                        out.append(dict(by_id[lid], score=round(item["score"] * 0.5, 4)))
        return out[:top_k]


class CoreMemoryManager:
    def __init__(self, workspace, max_block_chars=1500):
        self.dir = Path(workspace) / ".myagent"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.core_path = self.dir / "core_memory.json"
        self.max_block_chars = max_block_chars
        self.blocks = self._load_core()
        self.archival = EpisodicSemanticMemory(workspace, store_name="archival_memory.json")

    def _load_core(self):
        if self.core_path.exists():
            try:
                return json.loads(self.core_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"project": "", "scratchpad": ""}

    def _save_core(self):
        self.core_path.write_text(json.dumps(self.blocks, indent=1), encoding="utf-8")

    def read_block(self, label):
        return self.blocks.get(label, "")

    def edit_block(self, label, content, mode="replace"):
        content = str(content)
        if mode == "append" and label in self.blocks and self.blocks[label]:
            combined = self.blocks[label] + "\n" + content
        else:
            combined = content
        if len(combined) > self.max_block_chars:
            combined = combined[-self.max_block_chars:]
        self.blocks[label] = combined
        self._save_core()
        return {"status": "ok", "label": label, "length": len(combined)}

    def archival_insert(self, content, tags=None):
        return self.archival.add_or_update(content, mem_type="archival", tags=tags)

    def archival_search(self, query, top_k=5):
        return self.archival.search(query, top_k=top_k)

    def render(self):
        non_empty = [f"[{k}]\n{v}" for k, v in self.blocks.items() if v.strip()]
        return "\n\n".join(non_empty)


class SleepTimeConsolidator:
    def __init__(self, workspace, episodic_memory=None, temporal_graph=None, ttt_trainer=None):
        self.workspace = Path(workspace)
        self.episodic = episodic_memory or EpisodicSemanticMemory(workspace)
        self.temporal = temporal_graph or TemporalMemoryGraph(workspace)
        self.ttt_trainer = ttt_trainer
        self._thread = None

    def consolidate_state(self, state):
        if state is None:
            return {"consolidated": False}
        task_id = getattr(state, "task_id", "task")
        goal = getattr(state, "goal", "")
        status = getattr(state, "status", "")
        files = list(getattr(state, "files_changed", []) or [])
        errors = list(getattr(state, "errors", []) or [])

        if status == "done" and goal:
            summary = f"Completed '{goal[:120]}' changing files {files}"
            self.episodic.add_or_update(summary, mem_type="episodic", tags=files, source=task_id)
            for f in files:
                self.temporal.assert_fact(f, "last_verified_task", task_id, source_task=task_id)
        elif errors:
            err_note = f"Encountered in '{goal[:80]}': {errors[-1][:160]}"
            self.episodic.add_or_update(err_note, mem_type="semantic", tags=["error"], source=task_id)

        return {"consolidated": True, "task_id": task_id, "notes": len(self.episodic.notes)}

    def consolidate_async(self, state):
        t = threading.Thread(target=self.consolidate_state, args=(state,), daemon=True)
        t.start()
        self._thread = t
        return t

    def join(self, timeout=5.0):
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
