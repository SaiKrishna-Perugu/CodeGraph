"""Embedders and a content-addressed embedding cache.

Vectors are keyed by (model, sha256(card text)): unchanged cards are never re-embedded, renamed
files reuse vectors, and two models can coexist in one index for A/B comparisons.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from codegraph.retrieval.text import tokenize
from codegraph.store import Store

ALIASES = {
    "jina-code": "jinaai/jina-embeddings-v2-base-code",
    "bge-small": "BAAI/bge-small-en-v1.5",
}


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic feature-hashing 'embedding' of identifier tokens. No model download; used in
    tests and as a dependency-free fallback. It is a lexical method, not a semantic one."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class FastEmbedEmbedder:
    """ONNX models via fastembed (CPU, no torch). Default: jina-embeddings-v2-base-code (768-d)."""

    def __init__(self, model: str, batch_size: int = 16) -> None:
        self.name = ALIASES.get(model, model)
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding  # optional dependency: `pip install codegraph-rag[embed]`

            self._model = TextEmbedding(self.name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vecs = list(self.model.passage_embed(list(texts), batch_size=self.batch_size))
        return _normalize(np.asarray(vecs, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(np.asarray(next(iter(self.model.query_embed([text]))), dtype=np.float32))


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


def get_embedder(name: str | None) -> Embedder | None:
    if not name or name == "none":
        return None
    if name.startswith("hash"):
        dim = int(name.split("-", 1)[1]) if "-" in name else 1024
        return HashEmbedder(dim)
    return FastEmbedEmbedder(name)


def ensure_embeddings(
    store: Store,
    embedder: Embedder,
    items: Sequence[tuple[str, str]],  # (sha, text)
    batch: int = 64,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Embed every (sha, text) whose vector is not cached yet. Returns the number embedded."""
    have = {r[0] for r in store.conn.execute("SELECT sha FROM embeddings WHERE model = ?", (embedder.name,))}
    todo = list({sha: text for sha, text in items if sha not in have}.items())
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        vecs = embedder.embed_documents([t for _, t in chunk])
        store.conn.executemany(
            "INSERT OR REPLACE INTO embeddings(model, sha, vec) VALUES (?, ?, ?)",
            [(embedder.name, sha, v.astype(np.float32).tobytes()) for (sha, _), v in zip(chunk, vecs)],
        )
        store.commit()
        if progress:
            progress(min(i + batch, len(todo)), len(todo))
    return len(todo)


def load_matrix(store: Store, model: str, shas: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Matrix aligned with `shas` (zero rows where missing) and a boolean mask of present rows."""
    found = {r[0]: r[1] for r in store.conn.execute("SELECT sha, vec FROM embeddings WHERE model = ?", (model,))}
    if not found:
        return np.zeros((len(shas), 0), np.float32), np.zeros(len(shas), bool)
    dim = len(next(iter(found.values()))) // 4
    m = np.zeros((len(shas), dim), np.float32)
    mask = np.zeros(len(shas), bool)
    for i, sha in enumerate(shas):
        blob = found.get(sha)
        if blob is not None:
            m[i] = np.frombuffer(blob, dtype=np.float32)
            mask[i] = True
    return m, mask


def timed_embed_query(embedder: Embedder, text: str) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    v = embedder.embed_query(text)
    return v, time.perf_counter() - t0
