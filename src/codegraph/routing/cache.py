"""Semantic answer cache with *structural* invalidation.

A generic semantic cache has two failure modes: false hits on similar-but-different questions
(tuned away with the similarity threshold) and stale hits after the code changes (which no
threshold can fix). Here every entry records the content hash of each file its evidence came
from. On a candidate hit those hashes are compared with the live index; if any cited file changed
or disappeared, the entry is deleted and the lookup is a miss. Staleness becomes a correctness
rule instead of a tuning problem.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass

import numpy as np

from codegraph.retrieval.embed import Embedder
from codegraph.store import Store

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_cache (
    id INTEGER PRIMARY KEY,
    norm_hash TEXT NOT NULL,
    question TEXT NOT NULL,
    embedder TEXT NOT NULL,
    qvec BLOB,
    answer_json TEXT NOT NULL,
    files_json TEXT NOT NULL,      -- [[path, sha256], ...] of every file the evidence came from
    created_at INTEGER NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_cache_norm ON answer_cache(norm_hash);
"""


def normalize(question: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.`]", " ", question.lower())).strip()


@dataclass
class CacheHit:
    answer: dict
    similarity: float
    exact: bool
    entry_id: int


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    stale_evictions: int = 0


class SemanticCache:
    def __init__(self, store: Store, embedder: Embedder | None, threshold: float = 0.92) -> None:
        self.store = store
        self.conn = store.conn
        self.conn.executescript(_SCHEMA)
        self.embedder = embedder
        self.threshold = threshold
        self.stats = CacheStats()

    # ---- structural fingerprint ---------------------------------------------------------------
    def files_for(self, qnames: list[str]) -> list[tuple[str, str]]:
        if not qnames:
            return []
        marks = ",".join("?" * len(qnames))
        rows = self.conn.execute(
            f"SELECT DISTINCT f.path, f.sha256 FROM symbols s JOIN files f ON f.path = s.path WHERE s.qname IN ({marks})",
            qnames,
        ).fetchall()
        return sorted((r["path"], r["sha256"]) for r in rows)

    def _fresh(self, files: list[tuple[str, str]]) -> bool:
        current = dict(self.conn.execute("SELECT path, sha256 FROM files").fetchall()) if files else {}
        return all(current.get(path) == sha for path, sha in files)

    # ---- API ------------------------------------------------------------------------------------
    def lookup(self, question: str) -> CacheHit | None:
        norm = normalize(question)
        nh = hashlib.sha256(norm.encode()).hexdigest()
        candidates: list[tuple[float, bool, object]] = []
        for row in self.conn.execute("SELECT * FROM answer_cache WHERE norm_hash = ?", (nh,)):
            candidates.append((1.0, True, row))
        if not candidates and self.embedder is not None:
            rows = self.conn.execute(
                "SELECT * FROM answer_cache WHERE embedder = ? AND qvec IS NOT NULL", (self.embedder.name,)
            ).fetchall()
            if rows:
                q = self.embedder.embed_query(question).astype(np.float32)
                m = np.stack([np.frombuffer(r["qvec"], dtype=np.float32) for r in rows])
                sims = m @ q
                for i in np.argsort(-sims)[:5]:
                    if sims[i] >= self.threshold:
                        candidates.append((float(sims[i]), False, rows[int(i)]))
        for sim, exact, row in candidates:
            files = [tuple(x) for x in json.loads(row["files_json"])]
            if not self._fresh(files):
                self.conn.execute("DELETE FROM answer_cache WHERE id = ?", (row["id"],))
                self.store.commit()
                self.stats.stale_evictions += 1
                continue
            self.conn.execute("UPDATE answer_cache SET hits = hits + 1 WHERE id = ?", (row["id"],))
            self.store.commit()
            self.stats.hits += 1
            return CacheHit(json.loads(row["answer_json"]), sim, exact, row["id"])
        self.stats.misses += 1
        return None

    def put(self, question: str, answer: dict, evidence_qnames: list[str]) -> int:
        norm = normalize(question)
        qvec = self.embedder.embed_query(question).astype(np.float32).tobytes() if self.embedder else None
        cur = self.conn.execute(
            "INSERT INTO answer_cache(norm_hash, question, embedder, qvec, answer_json, files_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                hashlib.sha256(norm.encode()).hexdigest(),
                question,
                self.embedder.name if self.embedder else "",
                qvec,
                json.dumps(answer),
                json.dumps(self.files_for(evidence_qnames)),
                int(time.time()),
            ),
        )
        self.store.commit()
        return int(cur.lastrowid)

    def clear(self) -> int:
        n = self.conn.execute("DELETE FROM answer_cache").rowcount
        self.store.commit()
        return n

    def size(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM answer_cache").fetchone()[0]
