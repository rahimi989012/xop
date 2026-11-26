import ast
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


class CodeGraphRetriever:
    def __init__(self, workspace_path="."):
        self.workspace = Path(workspace_path).resolve()
        self.docs = []
        self.doc_tokens = []
        self.doc_freqs = Counter()
        self.avg_dl = 0.0
        self.symbols = {}
        self.call_graph = defaultdict(set)
        self.reverse_graph = defaultdict(set)
        self.file_symbols = defaultdict(set)
        self.k1 = 1.5
        self.b = 0.75
        self.index()

    def _tokenize(self, text):
        return [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text) if len(t) > 1]

    def _extract_graph(self, path, text):
        rel = str(path.relative_to(self.workspace))
        if not rel.endswith(".py"):
            return
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.symbols[node.name] = {"path": rel, "line": node.lineno}
                    self.file_symbols[rel].add(node.name)
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            callee = None
                            if isinstance(sub.func, ast.Name):
                                callee = sub.func.id
                            elif isinstance(sub.func, ast.Attribute):
                                callee = sub.func.attr
                            if callee:
                                self.call_graph[node.name].add(callee)
                                self.reverse_graph[callee].add(node.name)
                elif isinstance(node, ast.ClassDef):
                    self.symbols[node.name] = {"path": rel, "line": node.lineno}
                    self.file_symbols[rel].add(node.name)
        except Exception:
            pass

    def index(self):
        self.docs = []
        self.doc_tokens = []
        self.doc_freqs = Counter()
        self.symbols = {}
        self.call_graph = defaultdict(set)
        self.reverse_graph = defaultdict(set)
        self.file_symbols = defaultdict(set)

        ignored = {".git", ".venv", "__pycache__", ".ruff_cache", "node_modules"}
        total_len = 0
        for f in sorted(self.workspace.rglob("*")):
            if not f.is_file() or any(part in ignored for part in f.parts):
                continue
            if f.suffix not in {".py", ".sh", ".ps1", ".cs", ".java", ".md", ".json", ".yml", ".yaml"}:
                continue
            try:
                text = f.read_text(errors="replace")
                tokens = self._tokenize(text)
                if not tokens:
                    continue
                rel = str(f.relative_to(self.workspace))
                self.docs.append({"path": rel, "text": text})
                self.doc_tokens.append(tokens)
                total_len += len(tokens)
                for t in set(tokens):
                    self.doc_freqs[t] += 1
                self._extract_graph(f, text)
            except Exception:
                continue

        num_docs = len(self.docs)
        self.avg_dl = (total_len / float(num_docs)) if num_docs > 0 else 1.0

    def _dense_sim(self, q_tokens, doc_toks):
        q_cnt = Counter(q_tokens)
        d_cnt = Counter(doc_toks)
        common = set(q_cnt.keys()) & set(d_cnt.keys())
        if not common:
            return 0.0
        dot = sum(q_cnt[k] * d_cnt[k] for k in common)
        norm_q = math.sqrt(sum(v * v for v in q_cnt.values()))
        norm_d = math.sqrt(sum(v * v for v in d_cnt.values()))
        if norm_q == 0 or norm_d == 0:
            return 0.0
        return dot / (norm_q * norm_d)

    def ppr_search(self, query_text, top_k=5, damping=0.85, iters=15):
        if not self.docs:
            return []
        q_tokens = self._tokenize(query_text)
        if not q_tokens:
            return []

        nodes = set(self.symbols.keys())
        for src, dsts in self.call_graph.items():
            nodes.add(src)
            nodes.update(dsts)
        nodes.update(d["path"] for d in self.docs)
        if not nodes:
            return self.query(query_text, top_k=top_k, use_ppr=False)

        adj = defaultdict(set)
        for src, dsts in self.call_graph.items():
            for dst in dsts:
                adj[src].add(dst)
                adj[dst].add(src)
        for path, syms in self.file_symbols.items():
            for s in syms:
                adj[path].add(s)
                adj[s].add(path)

        seed = {}
        q_set = set(q_tokens)
        for sym in self.symbols:
            if sym.lower() in q_set or any(qt in sym.lower() for qt in q_set):
                seed[sym] = seed.get(sym, 0.0) + 1.0
        for i, doc in enumerate(self.docs):
            overlap = len(q_set & set(self.doc_tokens[i]))
            if overlap > 0:
                seed[doc["path"]] = seed.get(doc["path"], 0.0) + float(overlap)

        if not seed:
            return self.query(query_text, top_k=top_k, use_ppr=False)

        total_seed = sum(seed.values())
        personal = {k: v / total_seed for k, v in seed.items()}
        ranks = dict(personal)

        for _ in range(iters):
            nxt = {k: (1.0 - damping) * personal.get(k, 0.0) for k in nodes}
            for u, rank_u in ranks.items():
                nbrs = adj.get(u)
                if not nbrs:
                    continue
                share = damping * rank_u / float(len(nbrs))
                for v in nbrs:
                    nxt[v] = nxt.get(v, 0.0) + share
            ranks = nxt

        doc_map = {d["path"]: d for d in self.docs}
        ranked_docs = []
        for path, doc in doc_map.items():
            score = ranks.get(path, 0.0)
            for s in self.file_symbols.get(path, ()):
                score += ranks.get(s, 0.0)
            if score > 0:
                ranked_docs.append((score, doc))
        ranked_docs.sort(key=lambda x: x[0], reverse=True)

        results = []
        for sc, doc in ranked_docs[:top_k]:
            matched_symbols = [
                {"symbol": s, "line": self.symbols[s]["line"], "calls": list(self.call_graph.get(s, []))}
                for s in sorted(self.file_symbols.get(doc["path"], ()))[:5]
                if s in self.symbols
            ]
            results.append({
                "path": doc["path"],
                "score": round(sc, 4),
                "symbols": matched_symbols,
                "preview": doc["text"][:300].strip(),
            })
        return results

    def query(self, query_text, top_k=5, use_ppr=False):
        if use_ppr:
            return self.ppr_search(query_text, top_k=top_k)
        if not self.docs:
            return []
        q_tokens = self._tokenize(query_text)
        if not q_tokens:
            return []

        n = len(self.docs)
        scores = []
        for i, doc in enumerate(self.docs):
            tokens = self.doc_tokens[i]
            dl = len(tokens)
            bm25 = 0.0
            doc_cnt = Counter(tokens)
            for qt in q_tokens:
                if qt in doc_cnt:
                    df = self.doc_freqs.get(qt, 0)
                    idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                    tf = doc_cnt[qt]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                    bm25 += idf * ((tf * (self.k1 + 1.0)) / denom)

            dense = self._dense_sim(q_tokens, tokens)
            total_score = bm25 + 2.0 * dense
            if total_score > 0:
                scores.append((total_score, doc))

        scores.sort(key=lambda x: x[0], reverse=True)
        results = []
        for sc, doc in scores[:top_k]:
            matched_symbols = []
            for qt in q_tokens:
                if qt in self.symbols and self.symbols[qt]["path"] == doc["path"]:
                    matched_symbols.append({
                        "symbol": qt,
                        "line": self.symbols[qt]["line"],
                        "calls": list(self.call_graph.get(qt, [])),
                    })
            results.append({
                "path": doc["path"],
                "score": round(sc, 4),
                "symbols": matched_symbols,
                "preview": doc["text"][:300].strip(),
            })
        return results


HippoRAGRetriever = CodeGraphRetriever

