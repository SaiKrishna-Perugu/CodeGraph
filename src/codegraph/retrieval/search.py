"""Symbol retrieval (the system) and chunk retrieval (the naive-RAG baseline), same machinery.

Both use BM25 over identifier tokens + optional dense vectors, fused with reciprocal-rank fusion.
The only difference is the unit: a symbol card vs. a fixed-size window of a file. That isolates
the variable the benchmark is meant to measure.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from codegraph.retrieval.bm25 import BM25
from codegraph.retrieval.cards import apply_withholding, card_text
from codegraph.retrieval.embed import Embedder, ensure_embeddings, load_matrix
from codegraph.retrieval.text import tokenize
from codegraph.security import redact
from codegraph.store import Store

RRF_K = 60
DEPTH = 100
MODES = ("bm25", "dense", "hybrid")
# Test functions have long descriptive names ("test_redirect_301") that out-match the implementation for
# "how does X work" questions. Down-weight them unless the query is about tests. Applied identically to
# the chunk baseline so the comparison stays fair.
TEST_PRIOR = 0.35
_TEST_QUERY = re.compile(r"\btest(s|ed|ing)?\b|\bfixture|\bpytest\b", re.I)


def is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1] if parts else ""
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
    )


@dataclass(frozen=True)
class Doc:
    key: str  # qname for cards, "path:start-end" for chunks
    path: str
    kind: str
    start_line: int
    end_line: int
    text: str
    tokens: tuple[str, ...]

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Hit:
    doc: Doc
    score: float
    bm25_rank: int | None
    dense_rank: int | None

    @property
    def key(self) -> str:
        return self.doc.key


class _Index:
    def __init__(self, store: Store, docs: list[Doc], embedder: Embedder | None, embed_missing: bool) -> None:
        self.docs = docs
        self.is_test = [is_test_path(d.path) for d in docs]
        self.bm25 = BM25([list(d.tokens) for d in docs])
        self.embedder = embedder
        self.matrix = None
        if embedder is not None:
            shas = [d.sha for d in docs]
            if embed_missing:
                ensure_embeddings(store, embedder, [(d.sha, d.text) for d in docs])
            m, mask = load_matrix(store, embedder.name, shas)
            if mask.any():
                self.matrix, self.mask = m, mask

    def search(self, query: str, k: int = 10, mode: str = "hybrid", test_prior: float | None = None) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        bm = {}
        if mode in ("bm25", "hybrid"):
            bm = {i: r for r, (i, _) in enumerate(self.bm25.search(tokenize(query), DEPTH), start=1)}
        dn = {}
        if mode in ("dense", "hybrid") and self.matrix is not None and self.embedder is not None:
            q = self.embedder.embed_query(query)
            sims = self.matrix @ q.astype(np.float32)
            sims[~self.mask] = -np.inf
            top = np.argsort(-sims)[:DEPTH]
            dn = {int(i): r for r, i in enumerate(top, start=1) if np.isfinite(sims[i])}
        elif mode == "dense":
            raise RuntimeError("dense retrieval requested but no embeddings are available (run `codegraph embed`)")
        fused: dict[int, float] = {}
        for ranks in (bm, dn):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
        if test_prior is None:
            test_prior = 1.0 if _TEST_QUERY.search(query) else TEST_PRIOR
        if test_prior != 1.0:
            for i in fused:
                if self.is_test[i]:
                    fused[i] *= test_prior
        order = sorted(fused, key=lambda i: (-fused[i], self.docs[i].key))[:k]
        return [Hit(self.docs[i], fused[i], bm.get(i), dn.get(i)) for i in order]


class SymbolRetriever(_Index):
    def __init__(
        self,
        store: Store,
        embedder: Embedder | None = None,
        kinds: tuple[str, ...] = ("function", "method", "class", "module"),
        embed_missing: bool = True,
    ) -> None:
        rows = store.conn.execute(
            f"SELECT c.qname, c.path, c.kind, c.start_line, s.end_line, c.head, c.doc, c.body "
            f"FROM cards c JOIN symbols s ON s.qname = c.qname WHERE c.kind IN ({','.join('?' * len(kinds))}) "
            f"ORDER BY c.qname",
            kinds,
        ).fetchall()
        docs = []
        for r in rows:
            # Field weighting by repetition: names and signatures matter most, then docstrings.
            toks = tokenize(r["head"]) * 3 + tokenize(r["doc"]) * 2 + tokenize(r["body"])
            docs.append(
                Doc(r["qname"], r["path"], r["kind"], r["start_line"], r["end_line"],
                    card_text(r["head"], r["doc"], r["body"]), tuple(toks))
            )
        super().__init__(store, docs, embedder, embed_missing)


class ChunkRetriever(_Index):
    """Naive RAG baseline: line-aligned windows of ~`max_chars` characters with a small overlap."""

    def __init__(
        self, store: Store, embedder: Embedder | None = None, max_chars: int = 4000, overlap_lines: int = 5,
        embed_missing: bool = True,
    ) -> None:
        root = Path(store.get_meta("repo_root") or ".")
        docs = []
        for (path,) in store.conn.execute("SELECT path FROM files ORDER BY path"):
            lines = (root / path).read_text("utf-8", "replace").splitlines()
            lines = apply_withholding(lines, store.withheld_ranges(path), path)  # same shield as the system
            for start, end in _windows(lines, max_chars, overlap_lines):
                text = redact(f"# {path}\n" + "\n".join(lines[start - 1 : end]))
                docs.append(Doc(f"{path}:{start}-{end}", path, "chunk", start, end, text, tuple(tokenize(text))))
        super().__init__(store, docs, embedder, embed_missing)


def _windows(lines: list[str], max_chars: int, overlap: int):
    i, n = 0, len(lines)
    while i < n:
        size, j = 0, i
        while j < n and (size + len(lines[j]) + 1 <= max_chars or j == i):
            size += len(lines[j]) + 1
            j += 1
        yield i + 1, j  # 1-based inclusive
        if j >= n:
            break
        i = max(j - overlap, i + 1)
