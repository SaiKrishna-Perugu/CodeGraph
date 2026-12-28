"""Incremental indexing.

Parsing is the expensive step, so only files whose content hash changed are re-parsed. Edge
resolution is then re-run for the call sites whose answer *could* have changed:

* call sites inside added/changed files;
* call sites whose last name segment equals the short name (or parent short name, for
  constructor edges) of any symbol added, removed or modified — this covers inherited methods,
  re-pointed heuristic edges and short names that became ambiguous;
* every call site in a file that imports from a touched module (covers re-exports).

`tests/test_incremental.py` checks the invariant that matters: an incremental index is
identical to a from-scratch index of the same tree.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from codegraph.discovery import scan
from codegraph.parser import PythonParser
from codegraph.retrieval.cards import build_cards, withhold_docstring
from codegraph.resolver import RESOLVED, Resolver
from codegraph.security import redact, scan_injection, scan_secrets
from codegraph.security.injection import FILE_PRAGMA
from codegraph.models import Symbol
from codegraph.store import Store

MAX_FILE_BYTES = 1_000_000


@dataclass
class IndexReport:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    skipped: list[str] = field(default_factory=list)
    ignored: int = 0  # .py files excluded by .gitignore
    gitignore_applied: bool = True
    calls_resolved: int = 0
    seconds: float = 0.0

    @property
    def touched(self) -> int:
        return len(self.added) + len(self.changed) + len(self.deleted)


def index_repo(
    repo: str | Path, store: Store, full: bool = False, scan_injection_enabled: bool = True, exclude: Iterable[str] = (),
    progress: Callable[[int, int], None] | None = None,  # (files parsed, files to parse)
) -> IndexReport:
    """Index `repo` into `store`, following .gitignore and leaving out the folders in `exclude`.

    `scan_injection_enabled=False` exists only for red-team baselines
    (measuring what reaches a model *without* the shield); never disable it in normal use."""
    t0 = time.perf_counter()
    repo = Path(repo).resolve()
    report = IndexReport()
    if full:
        store.delete_files(list(store.file_hashes()))
    store.set_meta("repo_root", str(repo))

    previous = store.file_hashes()
    current: dict[str, tuple[str, bytes]] = {}
    found = scan(repo, exclude)
    report.ignored, report.gitignore_applied = len(found.ignored), found.gitignore_applied
    for rel in found.files:
        try:
            data = (repo / rel).read_bytes()  # read-only access: the indexer never writes to the repo
        except OSError:
            report.skipped.append(rel)
            continue
        if len(data) > MAX_FILE_BYTES:
            report.skipped.append(rel)
            continue
        current[rel] = (hashlib.sha256(data).hexdigest(), data)

    for rel, (sha, _) in current.items():
        if rel not in previous:
            report.added.append(rel)
        elif previous[rel] != sha:
            report.changed.append(rel)
        else:
            report.unchanged += 1
    report.deleted = sorted(set(previous) - set(current))

    stale = report.changed + report.deleted
    touched_names: set[str] = set()
    touched_modules: set[str] = set()
    if stale:
        marks = ",".join("?" * len(stale))
        for r in store.conn.execute(f"SELECT name, parent FROM symbols WHERE path IN ({marks})", stale):
            touched_names.add(r["name"])
            if r["parent"]:
                touched_names.add(r["parent"].rsplit(".", 1)[-1])
        touched_modules |= {r["module"] for r in store.conn.execute(f"SELECT module FROM files WHERE path IN ({marks})", stale)}
        store.delete_files(stale)

    parser = PythonParser()
    fresh = report.added + report.changed
    for n, rel in enumerate(fresh):
        if progress is not None:
            progress(n, len(fresh))
        sha, data = current[rel]
        pf = parser.parse(rel, data)
        text = data.decode("utf-8", "replace")
        injections = scan_injection(pf.spans) if scan_injection_enabled and FILE_PRAGMA not in text else []
        withheld = [(f.line, f.end_line) for f in injections]
        # Shield at the single point of storage: a flagged docstring is replaced in the symbols table itself,
        # so every consumer (cards, evidence summaries, definition answers, MCP) sees the withheld version.
        symbols = [
            Symbol(**{**s.__dict__, "signature": redact(s.signature),
                      "docstring": redact(withhold_docstring(s, withheld, rel))})
            for s in pf.symbols
        ]
        store.insert_parsed(pf, sha, symbols)
        touched_modules.add(pf.module)
        for s in pf.symbols:
            touched_names.add(s.name)
            if s.parent:
                touched_names.add(s.parent.rsplit(".", 1)[-1])
        findings = [(rel, f.line, f.line, "secret", f.rule, 0, f.preview) for f in scan_secrets(text)]
        findings += [
            (rel, f.line, f.end_line, "injection", ",".join(f.rules), f.score, f"[{f.kind}] {f.excerpt}")
            for f in injections
        ]
        store.insert_findings(findings)
        store.insert_cards(build_cards(pf, symbols, text.splitlines(), withheld))

    report.calls_resolved = _resolve_affected(store, fresh, touched_names, touched_modules, everything=full)
    if fresh or report.deleted or full:  # open servers rebuild their search index when this changes
        store.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('index_version', ?)", (uuid.uuid4().hex,))
    store.set_meta("indexed_at", str(int(time.time())))
    store.commit()
    report.seconds = time.perf_counter() - t0
    return report


def _resolve_affected(
    store: Store, fresh: list[str], names: set[str], modules: set[str], everything: bool
) -> int:
    if everything:
        rows = store.calls_where("1 = 1")
    else:
        ids: dict[int, object] = {}

        def add(sql: str, params: list[str]) -> None:
            # Chunk to stay under SQLite's bound-parameter limit.
            for i in range(0, len(params), 500):
                chunk = params[i : i + 500]
                for r in store.calls_where(sql.format(",".join("?" * len(chunk))), chunk):
                    ids[r["id"]] = r

        add("path IN ({})", fresh)
        add("last_name IN ({})", sorted(names))
        if modules:
            importers = {
                r["path"]
                for r in store.conn.execute("SELECT path, target FROM imports")
                if any(r["target"] == m or r["target"].startswith(m + ".") for m in modules)
            }
            add("path IN ({})", sorted(importers))
        rows = list(ids.values())

    resolver = Resolver(store)
    updates = []
    for r in rows:
        dst, conf = resolver.resolve(r["path"], r["src"], r["expr"])
        updates.append((dst if conf in RESOLVED else None, conf, r["id"]))
    store.set_resolutions(updates)
    return len(updates)
