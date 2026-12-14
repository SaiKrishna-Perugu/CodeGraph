"""`codegraph` command-line interface.

The index lives outside the repository (default ./.codegraph/graph.db, or $CODEGRAPH_DB),
so indexing needs read-only access to the code.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import typer

# Repository text can contain any Unicode; never crash a legacy Windows console (cp1252) printing it.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

from codegraph.indexer import index_repo
from codegraph.queries import DEFAULT_MIN_CONFIDENCE, GraphQueries
from codegraph.store import Store

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Hybrid AST + call-graph code intelligence.")

DbOpt = typer.Option(None, "--db", help="Index database path (default: $CODEGRAPH_DB or ./.codegraph/graph.db)")
ConfOpt = typer.Option(DEFAULT_MIN_CONFIDENCE, "--min-confidence", help="exact | import | inherited | heuristic")


def _db(db: Path | None) -> Path:
    return db or Path(os.environ.get("CODEGRAPH_DB", ".codegraph/graph.db"))


def _open(db: Path | None) -> GraphQueries:
    path = _db(db)
    if not path.exists():
        typer.echo(f"No index at {path}. Run `codegraph index <repo>` first.", err=True)
        raise typer.Exit(2)
    return GraphQueries(Store(path))


def _one(q: GraphQueries, name: str) -> str:
    hits = q.lookup(name)
    if not hits:
        typer.echo(f"No symbol matches '{name}'.", err=True)
        raise typer.Exit(1)
    if len(hits) > 1 and hits[0].qname != name:
        typer.echo(f"'{name}' is ambiguous; using {hits[0].qname}. Other matches:", err=True)
        for h in hits[1:6]:
            typer.echo(f"  {h.qname}  ({h.citation})", err=True)
    return hits[0].qname


@app.command()
def index(
    repo: Path = typer.Argument(..., exists=True, file_okay=False, help="Repository root"),
    db: Path | None = DbOpt,
    full: bool = typer.Option(False, "--full", help="Rebuild from scratch instead of incrementally"),
) -> None:
    """Parse the repository and build or update the call graph (incremental by content hash)."""
    with Store(_db(db)) as store:
        r = index_repo(repo, store, full=full)
        s = GraphQueries(store).stats()
    typer.echo(
        f"indexed {len(r.added)} added, {len(r.changed)} changed, {len(r.deleted)} deleted, "
        f"{r.unchanged} unchanged in {r.seconds:.2f}s; re-resolved {r.calls_resolved} call sites"
    )
    typer.echo(
        f"graph: {s['files']} files, {s['symbols']} symbols, {s['edges']}/{s['call_sites']} call sites resolved "
        f"(internal resolution rate {s['internal_resolution_rate']:.1%})"
    )
    if s["findings"]:
        typer.echo(f"security findings: {s['findings']}  (see `codegraph findings`)")


@app.command()
def find(name: str, db: Path | None = DbOpt) -> None:
    """Look up symbols by qualified name, qualified-name suffix or short name."""
    q = _open(db)
    hits = q.lookup(name) or q.search(name)
    for h in hits:
        typer.echo(f"{h.kind:<8} {h.qname}  {h.citation}\n         {h.signature}" if h.signature else f"{h.kind:<8} {h.qname}  {h.citation}")
    if not hits:
        raise typer.Exit(1)


@app.command()
def callers(name: str, db: Path | None = DbOpt, min_confidence: str = ConfOpt) -> None:
    """Who calls this symbol? One line per call site, with its file:line."""
    q = _open(db)
    qname = _one(q, name)
    for e in q.callers(qname, min_confidence):
        typer.echo(f"{e.src}  {e.citation}  [{e.confidence}]")


@app.command()
def callees(name: str, db: Path | None = DbOpt, min_confidence: str = ConfOpt) -> None:
    """What does this symbol call?"""
    q = _open(db)
    qname = _one(q, name)
    for e in q.callees(qname, min_confidence):
        typer.echo(f"{e.dst}  {e.citation}  [{e.confidence}]")


@app.command()
def impact(
    name: str, db: Path | None = DbOpt, depth: int = typer.Option(3, "--depth"), min_confidence: str = ConfOpt
) -> None:
    """Blast radius: every symbol that transitively calls this one, nearest first."""
    q = _open(db)
    qname = _one(q, name)
    hits = q.impact(qname, depth, min_confidence)
    for h in hits:
        typer.echo(f"{'  ' * (h.depth - 1)}d{h.depth} {h.qname}  {h.path}:{h.start_line}")
    typer.echo(f"{len(hits)} symbols affected within depth {depth}", err=True)


@app.command()
def show(name: str, db: Path | None = DbOpt) -> None:
    """Print a symbol's source with line numbers (secrets redacted)."""
    q = _open(db)
    typer.echo(q.source(_one(q, name)))


@app.command()
def findings(db: Path | None = DbOpt, category: str | None = typer.Option(None, help="secret | injection")) -> None:
    """Security findings recorded at index time."""
    for f in _open(db).findings(category):
        typer.echo(f"{f['path']}:{f['line']}  {f['category']}/{f['rule']}  {f['detail']}")


@app.command()
def stats(db: Path | None = DbOpt) -> None:
    """Index statistics as JSON (resolution rate by confidence, findings)."""
    typer.echo(json.dumps(_open(db).stats(), indent=2))


@app.command(name="eval-trace", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def eval_trace(
    ctx: typer.Context,
    repo: Path = typer.Argument(..., exists=True, file_okay=False),
    db: Path | None = DbOpt,
    yes: bool = typer.Option(False, "--yes", help="Confirm you trust this repo: its test suite will be executed"),
) -> None:
    """Score the static call graph against edges observed while running the repo's pytest suite.

    EXECUTES THE REPOSITORY'S TESTS. Use only on trusted code, in a container or throwaway venv.
    Extra arguments are passed to pytest, e.g. `codegraph eval-trace ./httpx --yes -- -x tests/test_api.py`.
    """
    from codegraph.evaluation import compare, trace_pytest

    if not yes:
        typer.echo("Refusing to execute repository code without --yes (see --help).", err=True)
        raise typer.Exit(2)
    q = _open(db)
    runtime = trace_pytest(repo, list(ctx.args))
    typer.echo(json.dumps(compare(q.store, runtime), indent=2))


if __name__ == "__main__":
    app()
