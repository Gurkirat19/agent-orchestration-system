"""Persistent memory: SQLite episodic log + semantic TF-IDF recall.

Production mapping (documented, optional): swap SQLite for PostgreSQL
(set DATABASE_URL) and TF-IDF recall for ChromaDB embeddings — the
MemoryStore interface (add_episodic / add_semantic / recall) stays the same.
"""
from __future__ import annotations

import math
import os
import re
import sqlite3
import threading
import time
from collections import Counter

_STOP = set("the a an and or of to in for on with is are be this that it as at by from".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 2]


class MemoryStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or os.getenv("MEMORY_DB_PATH", "data/memory.db")
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodic(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, role TEXT,
                  content TEXT, ts REAL);
                CREATE TABLE IF NOT EXISTS semantic(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT,
                  source TEXT, ts REAL);
                CREATE TABLE IF NOT EXISTS audit(
                  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, actor TEXT,
                  action TEXT, detail TEXT, ts REAL);
                CREATE INDEX IF NOT EXISTS idx_episodic_run ON episodic(run_id);
                """)
            self._conn.commit()

    # -- episodic ---------------------------------------------------------
    MAX_SEMANTIC_ROWS = 10_000      # poisoning / disk-fill caps
    MAX_EPISODIC_ROWS = 50_000

    def _prune(self, table: str, cap: int) -> None:
        # table is an internal literal, never user input; values stay bound.
        self._conn.execute(
            f"DELETE FROM {table} WHERE id IN "
            f"(SELECT id FROM {table} ORDER BY id DESC LIMIT -1 OFFSET ?)", (cap,))

    def add_episodic(self, run_id: str, role: str, content: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO episodic(run_id,role,content,ts) VALUES(?,?,?,?)",
                (str(run_id)[:64], str(role)[:32], str(content)[:2000], time.time()))
            if cur.lastrowid % 100 == 0:
                self._prune("episodic", self.MAX_EPISODIC_ROWS)
            self._conn.commit()
            return cur.lastrowid

    def add_audit(self, run_id: str, actor: str, action: str, detail: str = "") -> int:
        """Append-only HITL decision log (approve/reject/edit)."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO audit(run_id,actor,action,detail,ts) VALUES(?,?,?,?,?)",
                (str(run_id)[:64], str(actor)[:32], str(action)[:32],
                 str(detail)[:500], time.time()))
            self._conn.commit()
            return cur.lastrowid

    def audit_log(self, run_id: str | None = None, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        q, args = "SELECT * FROM audit", ()
        if run_id:
            q, args = q + " WHERE run_id=?", (run_id,)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id DESC LIMIT ?",
                                      args + (limit,)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def episodic(self, run_id: str | None = None, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 100))  # LIMIT -1 would mean "all rows"
        q = "SELECT * FROM episodic"
        args: tuple = ()
        if run_id:
            q += " WHERE run_id=?"
            args = (run_id,)
        q += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(q, args + (limit,)).fetchall()
        return [dict(r) for r in reversed(rows)]

    # -- semantic ---------------------------------------------------------
    def add_semantic(self, content: str, source: str = "run") -> int:
        content = str(content).strip()
        if not content:
            raise ValueError("memory content must not be empty")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO semantic(content,source,ts) VALUES(?,?,?)",
                (content[:4000], str(source)[:80], time.time()))
            if cur.lastrowid % 100 == 0:
                self._prune("semantic", self.MAX_SEMANTIC_ROWS)
            self._conn.commit()
            return cur.lastrowid

    def semantic_all(self, limit: int = 100) -> list[dict]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM semantic ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def recall(self, query: str, top_k: int = 3) -> list[dict]:
        """TF-IDF cosine recall over semantic memory (no embeddings needed)."""
        top_k = max(1, min(int(top_k), 10))
        docs = self.semantic_all(limit=500)
        query = str(query)[:500]
        if not docs:
            return []
        doc_tokens = [_tokens(d["content"]) for d in docs]
        n = len(docs)
        df = Counter()
        for toks in doc_tokens:
            df.update(set(toks))
        idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

        def vec(toks):
            tf = Counter(toks)
            return {t: (1 + math.log(c)) * idf.get(t, math.log(n + 1) + 1)
                    for t, c in tf.items()}

        qv = vec(_tokens(query))
        qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for doc, toks in zip(docs, doc_tokens):
            dv = vec(toks)
            dot = sum(qv[t] * dv.get(t, 0.0) for t in qv)
            dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            score = dot / (qnorm * dnorm)
            if score > 0:
                scored.append({**doc, "score": round(score, 4)})
        scored.sort(key=lambda d: -d["score"])
        return scored[:top_k]

    def stats(self) -> dict:
        with self._lock:
            e = self._conn.execute("SELECT COUNT(*) c FROM episodic").fetchone()["c"]
            s = self._conn.execute("SELECT COUNT(*) c FROM semantic").fetchone()["c"]
        # No filesystem path in API responses (information disclosure).
        return {"episodic_count": e, "semantic_count": s, "backend": "sqlite+tfidf"}


    def close(self) -> None:
        with self._lock:
            self._conn.close()
