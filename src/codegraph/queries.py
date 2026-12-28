"""Deterministic graph queries. These are the 'verified subgraph' the LLM layer will synthesize over."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from codegraph.resolver import RESOLVED
from codegraph.retrieval.cards import apply_withholding
from codegraph.security import redact
from codegraph.store import Store

DEFAULT_MIN_CONFIDENCE = "heuristic"


def allowed_confidences(min_confidence: str = DEFAULT_MIN_CONFIDENCE) -> tuple[str, ...]:
    if min_confidence not in RESOLVED:
        raise ValueError(f"min_confidence must be one of {RESOLVED}")
    return RESOLVED[: RESOLVED.index(min_confidence) + 1]


@dataclass(frozen=True)
class Hit:
    qname: str
    kind: str
    path: str
    start_line: int
    end_line: int
    signature: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}"


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    path: str  # file of the call site
    line: int  # line of the call site
    confidence: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class ImpactHit:
    qname: str
    depth: int
    path: str
    start_line: int


class GraphQueries:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.conn = store.conn

    def lookup(self, name: str, limit: int = 20) -> list[Hit]:
        """Exact qname, then qname suffix ('Client.send'), then short name."""
        sql = "SELECT qname, kind, path, start_line, end_line, signature FROM symbols WHERE {} ORDER BY qname LIMIT ?"
        for where, arg in (("qname = ?", name), ("qname LIKE ? ESCAPE '\\'", "%." + _like(name)), ("name = ?", name)):
            rows = self.conn.execute(sql.format(where), (arg, limit)).fetchall()
            if rows:
                return [Hit(**dict(r)) for r in rows]
        return []

    def search(self, text: str, limit: int = 20) -> list[Hit]:
        pat = f"%{_like(text)}%"
        rows = self.conn.execute(
            "SELECT qname, kind, path, start_line, end_line, signature FROM symbols"
            " WHERE qname LIKE ? ESCAPE '\\' OR docstring LIKE ? ESCAPE '\\' ORDER BY length(qname) LIMIT ?",
            (pat, pat, limit),
        ).fetchall()
        return [Hit(**dict(r)) for r in rows]

    def callers(self, qname: str, min_confidence: str = DEFAULT_MIN_CONFIDENCE) -> list[Edge]:
        return self._edges("dst = ?", qname, min_confidence)

    def callees(self, qname: str, min_confidence: str = DEFAULT_MIN_CONFIDENCE) -> list[Edge]:
        return self._edges("src = ?", qname, min_confidence)

    def _edges(self, where: str, qname: str, min_confidence: str) -> list[Edge]:
        conf = allowed_confidences(min_confidence)
        rows = self.conn.execute(
            f"SELECT src, dst, path, line, confidence FROM calls WHERE {where} AND confidence IN ({','.join('?' * len(conf))})"
            " ORDER BY path, line",
            (qname, *conf),
        ).fetchall()
        return [Edge(**dict(r)) for r in rows]

    def impact(self, qname: str, max_depth: int = 3, min_confidence: str = DEFAULT_MIN_CONFIDENCE) -> list[ImpactHit]:
        """Everything that transitively calls `qname` (reverse reachability), nearest first."""
        conf = allowed_confidences(min_confidence)
        marks = ",".join("?" * len(conf))
        rows = self.conn.execute(
            f"""
            WITH RECURSIVE up(qname, depth) AS (
                SELECT ?, 0
                UNION
                SELECT c.src, up.depth + 1 FROM calls c JOIN up ON c.dst = up.qname
                WHERE up.depth < ? AND c.confidence IN ({marks})
            )
            SELECT up.qname AS qname, MIN(up.depth) AS depth, s.path AS path, s.start_line AS start_line
            FROM up JOIN symbols s ON s.qname = up.qname
            WHERE up.qname != ?
            GROUP BY up.qname ORDER BY depth, up.qname
            """,
            (qname, max_depth, *conf, qname),
        ).fetchall()
        return [ImpactHit(**dict(r)) for r in rows]

    def source(self, qname: str, max_lines: int = 200, withhold: bool = True) -> str:
        """Numbered, secret-redacted source of a symbol, read from the repo on demand (never stored).

        Lines with prompt-injection findings are replaced by a marker unless `withhold=False`
        (a human reviewing findings may want to see them; a model or agent never should)."""
        row = self.conn.execute("SELECT path, start_line, end_line FROM symbols WHERE qname = ?", (qname,)).fetchone()
        root = self.store.get_meta("repo_root")
        if row is None or root is None:
            return ""
        lines = (Path(root) / row["path"]).read_text("utf-8", "replace").splitlines()
        if withhold:
            lines = apply_withholding(lines, self.store.withheld_ranges(row["path"]), row["path"])
        start, end = row["start_line"], min(row["end_line"], row["start_line"] + max_lines - 1)
        body = "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1))
        return redact(body)

    def findings(self, category: str | None = None) -> list[dict]:
        sql = "SELECT path, line, category, rule, score, detail FROM findings"
        args: tuple = ()
        if category:
            sql += " WHERE category = ?"
            args = (category,)
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY path, line", args)]

    def stats(self) -> dict:
        one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        by_conf = dict(self.conn.execute("SELECT confidence, COUNT(*) FROM calls GROUP BY confidence").fetchall())
        # Implicit calls are counted apart: most of the untyped ones are plain attribute reads, not calls.
        implicit = by_conf.pop("implicit", 0)
        by_conf.pop("untyped", None)
        total = sum(by_conf.values())
        resolved = sum(by_conf.get(c, 0) for c in RESOLVED)
        # Builtin and external calls have no repo target by definition: exclude them from the rate.
        internal = total - by_conf.get("builtin", 0) - by_conf.get("external", 0)
        return {
            "files": one("SELECT COUNT(*) FROM files"),
            "symbols": one("SELECT COUNT(*) FROM symbols"),
            "call_sites": total,
            "edges": resolved,
            "implicit_edges": implicit,
            "resolution_by_confidence": by_conf,
            "internal_resolution_rate": round(resolved / internal, 4) if internal else 0.0,
            "findings": dict(self.conn.execute("SELECT category, COUNT(*) FROM findings GROUP BY category").fetchall()),
        }


def _like(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
