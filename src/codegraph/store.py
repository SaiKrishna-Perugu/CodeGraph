"""SQLite persistence for the code graph.

One file per index, no server. Call edges live on the `calls` table (one row per call site with its
resolved target and a confidence label), so graph traversal is a recursive CTE.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from pathlib import Path

from codegraph.models import ParsedFile, Symbol

SCHEMA_VERSION = "4"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    module TEXT NOT NULL,
    is_package INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS symbols (
    qname TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    docstring TEXT NOT NULL DEFAULT '',
    parent TEXT,
    is_property INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS ix_symbols_path ON symbols(path);
CREATE TABLE IF NOT EXISTS imports (
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    binding TEXT NOT NULL,
    target TEXT NOT NULL,
    PRIMARY KEY (path, binding)
);
CREATE TABLE IF NOT EXISTS bases (
    class_qname TEXT NOT NULL,
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    expr TEXT NOT NULL,
    PRIMARY KEY (class_qname, position)
);
CREATE TABLE IF NOT EXISTS var_types (
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    scope TEXT NOT NULL,
    var TEXT NOT NULL,
    type_expr TEXT NOT NULL,
    PRIMARY KEY (scope, var)
);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    src TEXT NOT NULL,
    expr TEXT NOT NULL,
    last_name TEXT NOT NULL,
    line INTEGER NOT NULL,
    dst TEXT,
    confidence TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS ix_calls_dst ON calls(dst);
CREATE INDEX IF NOT EXISTS ix_calls_src ON calls(src);
CREATE INDEX IF NOT EXISTS ix_calls_last ON calls(last_name);
CREATE INDEX IF NOT EXISTS ix_calls_path ON calls(path);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    category TEXT NOT NULL,      -- secret | injection
    rule TEXT NOT NULL,
    score INTEGER NOT NULL DEFAULT 0,
    detail TEXT NOT NULL
);
-- One retrieval unit per symbol. Built from the symbol's own file only, so it is rebuilt exactly
-- when that file is re-parsed. `sha` content-addresses the embedding cache.
CREATE TABLE IF NOT EXISTS cards (
    qname TEXT PRIMARY KEY,
    path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    head TEXT NOT NULL,
    doc TEXT NOT NULL,
    body TEXT NOT NULL,
    sha TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    sha TEXT NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (model, sha)
);
"""


_KEEP_ON_REBUILD = {"tenant_usage"}  # spend records are not derived from the code: never drop them


class IndexOutdated(RuntimeError):
    """The index was written by another CodeGraph version. Re-indexing the repository fixes it."""


class Store:
    """`rebuild=True` (only for indexing) empties an index of another schema version, so it can be filled again.
    Readers get `IndexOutdated` instead: silently serving an empty graph would look like a healthy service."""

    def __init__(self, db_path: str | Path, check_same_thread: bool = True, rebuild: bool = False) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Servers that run handlers on worker threads pass check_same_thread=False and serialize access.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=check_same_thread,
                                    timeout=30)  # a server records spend while an index run may be writing
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        found = None
        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'").fetchone():
            found = self.get_meta("schema_version")
        if found is not None and found != SCHEMA_VERSION:
            if not rebuild:
                self.conn.close()
                raise IndexOutdated(f"The index at {self.db_path} was made by another CodeGraph version "
                                    f"(format {found}, this version uses {SCHEMA_VERSION}). Index the repository again.")
            # Derived data only: drop and rebuild rather than migrate. The next `index` re-parses everything.
            tables = [r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                      if r[0] not in _KEEP_ON_REBUILD and not r[0].startswith("sqlite_")]
            self.conn.execute("PRAGMA foreign_keys = OFF")
            for t in tables:
                self.conn.execute(f'DROP TABLE IF EXISTS "{t}"')
            self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)
        if found != SCHEMA_VERSION:
            self.set_meta("schema_version", SCHEMA_VERSION)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- meta -------------------------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))
        self.conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    # ---- writes -----------------------------------------------------------------------------
    def file_hashes(self) -> dict[str, str]:
        return {r["path"]: r["sha256"] for r in self.conn.execute("SELECT path, sha256 FROM files")}

    def delete_files(self, paths: Iterable[str]) -> None:
        self.conn.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in paths])

    def insert_parsed(self, pf: ParsedFile, sha256: str, symbols: list[Symbol]) -> None:
        c = self.conn
        c.execute(
            "INSERT INTO files(path, module, is_package, sha256) VALUES (?, ?, ?, ?)",
            (pf.path, pf.module, int(pf.is_package), sha256),
        )
        c.executemany(
            "INSERT OR REPLACE INTO symbols(qname, name, kind, path, start_line, end_line, signature, docstring, parent,"
            " is_property) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (s.qname, s.name, s.kind, s.path, s.start_line, s.end_line, s.signature, s.docstring, s.parent,
                 int(s.is_property))
                for s in symbols
            ],
        )
        c.executemany(
            "INSERT OR REPLACE INTO imports(path, binding, target) VALUES (?, ?, ?)",
            [(pf.path, b, t) for b, t in pf.imports.items()],
        )
        c.executemany(
            "INSERT OR REPLACE INTO bases(class_qname, path, position, expr) VALUES (?, ?, ?, ?)",
            [(cls, pf.path, i, e) for cls, exprs in pf.bases.items() for i, e in enumerate(exprs)],
        )
        c.executemany(
            "INSERT OR REPLACE INTO var_types(path, scope, var, type_expr) VALUES (?, ?, ?, ?)",
            [(pf.path, scope, var, t) for (scope, var), t in pf.var_types.items()],
        )
        c.executemany(
            "INSERT INTO calls(path, src, expr, last_name, line) VALUES (?, ?, ?, ?, ?)",
            [(pf.path, cs.src, cs.expr, cs.last_name, cs.line) for cs in pf.calls],
        )

    def insert_findings(self, rows: Iterable[tuple[str, int, int, str, str, int, str]]) -> None:
        self.conn.executemany(
            "INSERT INTO findings(path, line, end_line, category, rule, score, detail) VALUES (?, ?, ?, ?, ?, ?, ?)",
            list(rows),
        )

    def insert_cards(self, rows: Iterable[tuple[str, str, str, int, str, str, str, str]]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO cards(qname, path, kind, start_line, head, doc, body, sha) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            list(rows),
        )

    def withheld_ranges(self, path: str) -> list[tuple[int, int]]:
        """Line ranges with prompt-injection findings: never shown to a model or an agent."""
        return [
            (r["line"], r["end_line"])
            for r in self.conn.execute("SELECT line, end_line FROM findings WHERE path = ? AND category = 'injection'", (path,))
        ]

    def interface(self, path: str) -> list[tuple]:
        """Everything in a file that can change how calls in *other* files resolve (no line numbers, no locals)."""
        queries = (
            "SELECT module, is_package FROM files WHERE path = ?",
            "SELECT qname, kind, is_property FROM symbols WHERE path = ?",
            "SELECT binding, target FROM imports WHERE path = ?",
            "SELECT class_qname, position, expr FROM bases WHERE path = ?",
            "SELECT v.scope, v.var, v.type_expr FROM var_types v JOIN symbols s ON s.qname = v.scope"
            " WHERE v.path = ? AND (s.kind = 'class' OR v.var = '->')",
        )
        return [tuple(sorted(tuple(r) for r in self.conn.execute(sql, (path,)))) for sql in queries]

    def set_resolutions(self, rows: Iterable[tuple[str | None, str, int]]) -> None:
        self.conn.executemany("UPDATE calls SET dst = ?, confidence = ? WHERE id = ?", list(rows))

    def commit(self) -> None:
        self.conn.commit()

    # ---- bulk reads used by the resolver ---------------------------------------------------
    def all_symbols(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT qname, name, kind, path, parent, is_property FROM symbols").fetchall()

    def all_imports(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT path, binding, target FROM imports").fetchall()

    def all_bases(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT class_qname, path, position, expr FROM bases ORDER BY position").fetchall()

    def all_var_types(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT scope, var, type_expr FROM var_types").fetchall()

    def all_files(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT path, module, is_package FROM files").fetchall()

    def calls_where(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        return self.conn.execute(f"SELECT id, path, src, expr, last_name FROM calls WHERE {sql}", tuple(params)).fetchall()
