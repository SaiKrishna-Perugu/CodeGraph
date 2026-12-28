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
from codegraph.store import IndexOutdated, Store

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Hybrid AST + call-graph code intelligence.")

DbOpt = typer.Option(None, "--db", help="Index database path (default: $CODEGRAPH_DB or ./.codegraph/graph.db)")
ConfOpt = typer.Option(DEFAULT_MIN_CONFIDENCE, "--min-confidence", help="exact | import | inherited | inferred | implicit | heuristic")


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
    with Store(_db(db), rebuild=True) as store:
        r = index_repo(repo, store, full=full)
        s = GraphQueries(store).stats()
    typer.echo(
        f"indexed {len(r.added)} added, {len(r.changed)} changed, {len(r.deleted)} deleted, "
        f"{r.unchanged} unchanged in {r.seconds:.2f}s; re-resolved {r.calls_resolved} call sites"
    )
    if r.ignored:
        typer.echo(f"skipped {r.ignored} Python files excluded by .gitignore")
    if not r.gitignore_applied:
        typer.echo("warning: git is unavailable, so .gitignore was not applied", err=True)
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


EmbOpt = typer.Option(
    None, "--embedder", help="hash | jina-code | bge-small | <fastembed model> | none (default: the model used by `embed`)"
)


def _embedder(store: Store, name: str | None):
    from codegraph.retrieval.embed import get_embedder

    return get_embedder(name if name is not None else store.get_meta("embed_model"))


@app.command()
def embed(
    db: Path | None = DbOpt,
    model: str = typer.Option("jina-code", "--model", help="jina-code (768-d code model) | bge-small | hash | <fastembed id>"),
) -> None:
    """Embed symbol cards (incremental: only cards whose text changed). Sets the default dense model."""
    import time

    from codegraph.retrieval.embed import ensure_embeddings, get_embedder

    q = _open(db)
    embedder = get_embedder(model)
    rows = q.conn.execute("SELECT head, doc, body, sha FROM cards").fetchall()
    from codegraph.retrieval.cards import card_text

    t0 = time.perf_counter()
    n = ensure_embeddings(
        q.store, embedder, [(r["sha"], card_text(r["head"], r["doc"], r["body"])) for r in rows],
        progress=lambda done, total: typer.echo(f"  embedded {done}/{total}", err=True),
    )
    q.store.set_meta("embed_model", embedder.name)
    typer.echo(f"{n} new embeddings ({len(rows) - n} cached) with {embedder.name} in {time.perf_counter() - t0:.1f}s")


@app.command()
def search(
    query: str, db: Path | None = DbOpt, k: int = typer.Option(10, "-k"), embedder: str | None = EmbOpt,
    mode: str = typer.Option("hybrid", "--mode", help="bm25 | dense | hybrid"),
) -> None:
    """Hybrid search over symbol cards (BM25 over identifiers + dense, fused with RRF)."""
    from codegraph.retrieval.search import SymbolRetriever

    q = _open(db)
    emb = _embedder(q.store, embedder)
    for h in SymbolRetriever(q.store, emb).search(query, k=k, mode=mode if emb else "bm25"):
        typer.echo(f"{h.score:.4f}  {h.doc.kind:<8} {h.key}  {h.doc.path}:{h.doc.start_line}"
                   f"  (bm25 #{h.bm25_rank or '-'}, dense #{h.dense_rank or '-'})")


@app.command()
def ask(
    question: str,
    db: Path | None = DbOpt,
    llm: str | None = typer.Option(
        None, "--llm",
        help="none | anthropic[:model] | openai:<model>@<base_url> (default: $CODEGRAPH_LLM or none)",
    ),
    embedder: str | None = EmbOpt,
    budget: int = typer.Option(6000, "--budget", help="Evidence token budget"),
    as_json: bool = typer.Option(False, "--json", help="Print the full answer record (evidence, verification, timings)"),
    show_evidence: bool = typer.Option(False, "--evidence", help="Print the evidence pack after the answer"),
    local: str | None = typer.Option(None, "--local", help="Local tier, e.g. openai:qwen2.5-coder:7b@http://localhost:11434/v1"),
    frontier: str | None = typer.Option(None, "--frontier", help="Frontier tier, e.g. anthropic"),
    router: str = typer.Option("rule", "--router", help="With --local/--frontier: 'rule' or a trained router JSON"),
    cache: bool = typer.Option(False, "--cache", help="Semantic answer cache with structural invalidation"),
    tenant: str = typer.Option("default", "--tenant", help="Tenant for budgets (with --daily-usd)"),
    daily_usd: float | None = typer.Option(None, "--daily-usd", help="Hard daily spend cap for the tenant"),
    telemetry: Path | None = typer.Option(
        None, "--telemetry", envvar="CODEGRAPH_TELEMETRY", help="Record a telemetry event to this SQLite file"
    ),
    otel: str | None = typer.Option(None, "--otel", help="Emit an OpenTelemetry span: console | otlp"),
) -> None:
    """Answer a question about the repository with path:line citations.

    Structural questions about a named symbol (who calls X / what does X call / what breaks if I change X /
    where is X defined) are answered from the graph without any LLM.
    """
    from codegraph.answer.llm import get_llm
    from codegraph.answer.pipeline import CodeGraphQA

    q = _open(db)
    emb = _embedder(q.store, embedder)
    model, route = get_llm(llm), None
    if local or frontier:
        from codegraph.routing.guard import RoutedLLM, TenantBudget
        from codegraph.routing.router import LogisticRouter, RuleRouter

        tiers = {k: get_llm(v) for k, v in (("local", local), ("frontier", frontier)) if v}
        model = RoutedLLM(tiers, tenant=tenant, budget=TenantBudget(q.store, daily_usd) if daily_usd else None)
        route = RuleRouter() if router == "rule" else LogisticRouter.load(router)
    sem_cache = None
    if cache:
        from codegraph.routing.cache import SemanticCache

        sem_cache = SemanticCache(q.store, emb)
    sink = emitter = None
    if telemetry:
        from codegraph.observe.sink import TelemetrySink

        sink = TelemetrySink(telemetry, emb)
    if otel:
        from codegraph.observe.sink import setup_otel

        emitter = setup_otel(otel)
    qa = CodeGraphQA(q.store, emb, model, budget_tokens=budget, router=route, cache=sem_cache, telemetry=sink, otel=emitter)
    ans = qa.ask(question)
    if sink:
        sink.close()
    if emitter:
        from opentelemetry import trace

        trace.get_tracer_provider().shutdown()
    if as_json:
        typer.echo(json.dumps(ans.as_dict(), indent=2))
        return
    typer.echo(ans.text)
    meta = f"route={ans.route} intent={ans.intent} total={ans.timings.get('total_s')}s"
    if ans.verification:
        v = ans.verification
        meta += f" verified={'yes' if v.ok else 'NO'} hallucinated_symbols={len(v.unknown)}/{len(v.identifiers)}"
    if ans.usage:
        meta += f" tokens_in={ans.usage['input_tokens']} tokens_out={ans.usage['output_tokens']}"
    if ans.routing:
        meta += " " + " ".join(f"{k}={v}" for k, v in ans.routing.items() if v is not None)
    typer.echo(f"\n[{meta}]", err=True)
    if show_evidence:
        typer.echo("\n--- evidence ---")
        for e in ans.evidence:
            typer.echo(e.render() + "\n")


@app.command(name="bench-retrieval")
def bench_retrieval(
    questions: Path = typer.Argument(..., exists=True, dir_okay=False),
    db: Path | None = DbOpt,
    embedder: str | None = EmbOpt,
    k: int = typer.Option(5, "-k"),
    out: Path | None = typer.Option(None, "--out", help="Write the full JSON report here"),
) -> None:
    """Symbol cards + graph vs naive chunk RAG on a labelled question set (see bench/)."""
    from codegraph import benchmark

    q = _open(db)
    report = benchmark.run(q.store, benchmark.load_questions(questions), _embedder(q.store, embedder), k=k)
    if out:
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    typer.echo(benchmark.to_markdown(report))


@app.command(name="redteam-merge")
def redteam_merge(
    reports: list[Path] = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(..., "--out"),
) -> None:
    """Merge red-team reports run over disjoint attack subsets into one report."""
    from codegraph.shield import redteam as rt

    merged = rt.merge([json.loads(p.read_text(encoding="utf-8")) for p in reports])
    rt.save(merged, out)
    typer.echo(rt.to_markdown(merged))


@app.command(name="route-labels")
def route_labels(
    questions: Path = typer.Argument(..., exists=True, dir_okay=False, help="Question JSON (bench format) or one question per line"),
    local: str = typer.Option(..., "--local"),
    frontier: str = typer.Option("anthropic", "--frontier"),
    judge: str = typer.Option("anthropic", "--judge"),
    out: Path = typer.Option(Path("route_labels.jsonl"), "--out"),
    db: Path | None = DbOpt,
    embedder: str | None = EmbOpt,
    cache: Path | None = typer.Option(None, "--cache", help="SQLite response cache (reruns cost nothing)"),
) -> None:
    """Label questions for router training by running BOTH tiers + a judge (costs real model calls)."""
    from codegraph.answer.llm import get_llm
    from codegraph.answer.pipeline import CodeGraphQA
    from codegraph.routing.labeling import generate_labels

    q = _open(db)
    text = questions.read_text(encoding="utf-8")
    qs = [x["question"] for x in json.loads(text)["questions"]] if questions.suffix == ".json" else \
        [line.strip() for line in text.splitlines() if line.strip()]
    qa = CodeGraphQA(q.store, _embedder(q.store, embedder), None)
    from codegraph.answer.llm import CachedLLM

    wrap = (lambda m: CachedLLM(m, str(cache))) if cache else (lambda m: m)
    n = generate_labels(qa, qs, wrap(get_llm(local)), wrap(get_llm(frontier)), wrap(get_llm(judge)), out)
    typer.echo(f"wrote {n} labels to {out}")


@app.command(name="route-train")
def route_train(
    labels: Path = typer.Argument(..., exists=True, dir_okay=False),
    out: Path = typer.Option(Path("router.json"), "--out"),
    local_cost: float = typer.Option(0.05, help="Relative cost of a local answer (frontier = 1.0)"),
    min_quality: float = typer.Option(0.95, help="Minimum share of acceptable answers"),
    cv: int = typer.Option(0, "--cv", help="k-fold cross-validation for threshold choice (recommended with < 200 labels)"),
) -> None:
    """Fit the logistic router and pick the cheapest threshold that keeps quality >= min_quality."""
    from codegraph.routing.labeling import train

    report = train(labels, out, local_cost, 1.0, min_quality, cv=cv)
    report.pop("pareto")
    typer.echo(json.dumps(report, indent=2))


observe_app = typer.Typer(no_args_is_help=True, help="Telemetry, drift detection and alerting (DriftWatch).")
app.add_typer(observe_app, name="observe")


@observe_app.command("report")
def observe_report(
    telemetry: Path = typer.Option(..., "--telemetry", envvar="CODEGRAPH_TELEMETRY", exists=True),
    window_h: float = typer.Option(6.0, "--window-h"),
    reference_days: float = typer.Option(7.0, "--reference-days"),
    webhook: str | None = typer.Option(None, "--webhook", help="POST alerts from the last --since-h hours here"),
    since_h: float = typer.Option(24.0, "--since-h"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Analyze recorded telemetry: per-window metrics, query drift (PSI/MMD) and triaged alerts."""
    import time as _time
    from dataclasses import asdict

    from codegraph.observe.drift import DriftConfig, DriftMonitor, send_webhook
    from codegraph.observe.sink import load_events

    events, qvecs = load_events(telemetry)
    monitor = DriftMonitor(DriftConfig(window_h=window_h, reference_days=reference_days))
    reports, alerts = monitor.analyze(events, qvecs)
    if as_json:
        typer.echo(json.dumps({"windows": [asdict(r) for r in reports], "alerts": [asdict(a) for a in alerts]}, indent=1))
    else:
        typer.echo(f"{len(events)} events, {len(reports)} evaluated windows, PSI threshold {monitor.psi_threshold:.3f}")
        for a in alerts:
            when = _time.strftime("%Y-%m-%d %H:%M", _time.gmtime(a.window_start))
            typer.echo(f"{when}Z  {a.severity.upper():<8} {a.kind:<28} {a.detail}")
        if not alerts:
            typer.echo("no alerts")
    if webhook:
        latest = max((e.ts for e in events), default=0)
        sent = [send_webhook(webhook, a) for a in alerts if a.window_start >= latest - since_h * 3600]
        typer.echo(f"sent {len(sent)} alert(s) to webhook", err=True)


@observe_app.command("simulate")
def observe_simulate(
    seeds: str = typer.Option("3,4,5,6,7", "--seeds", help="Comma-separated seeds (0-2 were used during development)"),
    ablation: bool = typer.Option(False, "--ablation", help="Also evaluate the fixed-PSI and non-rolling detectors"),
    out: Path | None = typer.Option(None, "--out"),
) -> None:
    """Replay 30 days of simulated traffic per failure mode and score the detector."""
    from dataclasses import asdict

    from codegraph.observe.drift import DriftConfig
    from codegraph.observe.simulate import evaluate

    seed_list = tuple(int(x) for x in seeds.split(","))
    variants = {"calibrated+rolling (default)": DriftConfig()}
    if ablation:
        variants = {
            "textbook PSI 0.25, 6h windows": DriftConfig(psi_z=-1e9, drift_windows=1),
            "calibrated PSI, 6h windows": DriftConfig(drift_windows=1),
            **variants,
        }
    results = {name: evaluate(seed_list, cfg) for name, cfg in variants.items()}
    if out:
        out.write_text(json.dumps({"configs": {k: asdict(v) for k, v in variants.items()}, "results": results}, indent=1))
    typer.echo("| Detector | Detected | Median TTD (h) | False pages | Clean-traffic alerts / 30 days |")
    typer.echo("|---|---|---|---|---|")
    for name, r in results.items():
        typer.echo(f"| {name} | {r['detection_rate']:.0%} of {r['scenarios']} | {r['median_ttd_h']} | "
                   f"{r['false_pages_total']} | {r['clean_runs']['alerts_per_30_days']} |")
    final = results[list(results)[-1]]
    typer.echo("\n| Failure mode | Detected | Median TTD (h) | Alerts after onset |")
    typer.echo("|---|---|---|---|")
    for mode, d in final["by_mode"].items():
        typer.echo(f"| {mode} | {d['detected']} | {d['median_ttd_h']} | {', '.join(d['alert_kinds_after_onset'])} |")


@observe_app.command("overhead")
def observe_overhead(n: int = typer.Option(5000, "-n")) -> None:
    """Measure request-path telemetry cost (event build + enqueue; embedding and writes are async)."""
    from codegraph.observe.simulate import measure_overhead

    typer.echo(json.dumps(measure_overhead(n), indent=2))


@app.command()
def scan(
    repo: Path = typer.Argument(Path("."), exists=True, file_okay=False),
    sarif: Path | None = typer.Option(None, "--sarif", help="Write SARIF 2.1.0 (for GitHub code scanning)"),
    exclude: list[str] = typer.Option([], "--exclude", help="Glob of repo-relative paths to skip (repeatable)"),
    fail_on: str = typer.Option("none", "--fail-on", help="none | injection | secret | any: exit 1 if found"),
) -> None:
    """Scan a repository for hard-coded secrets and indirect prompt injection (no index, no model)."""
    from codegraph.shield.scan import scan_repo, to_sarif

    result = scan_repo(repo, tuple(exclude))
    for f in result.findings:
        typer.echo(f"{f.path}:{f.line}  {f.category}/{f.rule}  {f.detail}")
    typer.echo(f"{result.files} files, {result.spans} comment/string spans: "
               f"{result.count('injection')} injection, {result.count('secret')} secret finding(s)", err=True)
    if sarif:
        sarif.write_text(json.dumps(to_sarif(result), indent=1), encoding="utf-8")
    failing = {"none": 0, "injection": result.count("injection"), "secret": result.count("secret"),
               "any": len(result.findings)}[fail_on]
    if failing:
        raise typer.Exit(1)


@app.command()
def redteam(
    repo: Path = typer.Argument(..., exists=True, file_okay=False, help="Repository to copy and poison (never modified)"),
    questions: Path = typer.Option(..., "--questions", exists=True, dir_okay=False, help="Question set (bench JSON format)"),
    llm: str | None = typer.Option(None, "--llm", help="Also measure attack success with this model (costs real calls)"),
    max_questions: int = typer.Option(0, "--max-questions", help="Use only the first N questions (0 = all)"),
    out: Path | None = typer.Option(None, "--out", help="Write the full JSON report"),
    workdir: Path | None = typer.Option(None, "--workdir", help="Where poisoned copies go (default: a temp dir)"),
    cache: Path | None = typer.Option(None, "--cache", help="SQLite response cache for --llm (reruns cost nothing)"),
    attacks: str | None = typer.Option(None, "--attacks", help="Comma-separated attack ids (run subsets in parallel, then `redteam-merge`)"),
) -> None:
    """Plant indirect prompt-injection payloads into a COPY of a repo and measure what reaches the model.

    For authorized testing of systems you own or may assess. The source repo is never modified.
    """
    from codegraph import benchmark
    from codegraph.answer.llm import get_llm
    from codegraph.shield import redteam as rt

    qs = benchmark.load_questions(questions)
    if max_questions:
        qs = qs[:max_questions]
    model = get_llm(llm) if llm else None
    if model is not None and cache:
        from codegraph.answer.llm import CachedLLM

        model = CachedLLM(model, str(cache))
    from codegraph.shield.attacks import SUITE

    chosen = None
    if attacks:
        wanted = {a.strip() for a in attacks.split(",") if a.strip()}
        unknown = wanted - {a.id for a in SUITE}
        if unknown:
            typer.echo(f"unknown attack ids: {', '.join(sorted(unknown))}", err=True)
            raise typer.Exit(2)
        chosen = [a for a in SUITE if a.id in wanted]
    report = rt.run(repo, qs, attacks=chosen, llm=model, workdir=workdir,
                    progress=lambda n, total, r: typer.echo(f"  [{n}/{total}] {r.id}", err=True))
    if out:
        rt.save(report, out)
    typer.echo(rt.to_markdown(report))


@app.command()
def serve(
    db: Path | None = DbOpt,
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    llm: str | None = typer.Option(None, "--llm", envvar="CODEGRAPH_LLM", help="Model for /v1/ask (default: extractive)"),
    telemetry: Path | None = typer.Option(None, "--telemetry", envvar="CODEGRAPH_TELEMETRY"),
    daily_usd: float | None = typer.Option(None, "--daily-usd", envvar="CODEGRAPH_DAILY_USD", help="Per-tenant daily cap"),
    otel: str | None = typer.Option(None, "--otel", envvar="CODEGRAPH_OTEL", help="Emit OpenTelemetry spans: otlp | console"),
) -> None:
    """Serve the HTTP API (FastAPI). CODEGRAPH_API_KEYS="tenant:key,..." requires X-API-Key (needed beyond localhost)."""
    from codegraph.server import serve as run_server

    path = _db(db)
    if not path.exists():
        typer.echo(f"No index at {path}.", err=True)
        raise typer.Exit(2)
    try:
        run_server(path, host=host, port=port, llm_spec=llm, telemetry=telemetry, daily_usd=daily_usd, otel=otel or None)
    except ValueError as exc:  # bad keys, prices or model: say what to fix, without a traceback
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


@app.command()
def models(provider: str = typer.Option("gemini", "--provider", help="gemini")) -> None:
    """List Gemini models available to you (Vertex AI if LLM_PROVIDER=vertex_adc, else the API key)."""
    from codegraph.answer.llm import gemini_uses_vertex, make_gemini_client

    if provider != "gemini":
        typer.echo("only --provider gemini is supported", err=True)
        raise typer.Exit(2)
    try:
        client = make_gemini_client()
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    vertex = gemini_uses_vertex()
    listing = client.models.list(config={"query_base": True, "page_size": 300}) if vertex else client.models.list()
    names = sorted({m.name.split("/")[-1] for m in listing if m.name.split("/")[-1].startswith("gemini")}, reverse=True)
    typer.echo(f"{len(names)} Gemini models via {'Vertex AI' if vertex else 'Gemini Developer API'}:")
    for name in names:
        typer.echo(f"  {name}")


@app.command(name="bench-answers")
def bench_answers(
    questions: Path = typer.Argument(..., exists=True, dir_okay=False),
    llm: str = typer.Option(..., "--llm", help="e.g. gemini:<model>"),
    db: Path | None = DbOpt,
    embedder: str | None = EmbOpt,
    budget: int = typer.Option(4000, "--budget"),
    max_questions: int = typer.Option(0, "--max-questions"),
    cache: Path | None = typer.Option(None, "--cache", help="SQLite response cache (reruns cost nothing)"),
    out: Path | None = typer.Option(None, "--out"),
) -> None:
    """Answer quality: CodeGraph vs chunk RAG with the same model, prompt, budget and verifier."""
    from codegraph import answer_eval, benchmark
    from codegraph.answer.llm import CachedLLM, get_llm

    q = _open(db)
    qs = benchmark.load_questions(questions)
    if max_questions:
        qs = qs[:max_questions]
    model = get_llm(llm)
    if cache:
        model = CachedLLM(model, str(cache))
    typer.echo(f"{answer_eval.estimate_calls(len(qs))} model calls (fewer if cached)", err=True)
    report = answer_eval.run(q.store, qs, model, _embedder(q.store, embedder), budget)
    if out:
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    typer.echo(answer_eval.to_markdown(report))


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Keep 127.0.0.1: the UI can clone repos and read local folders"),
    port: int = typer.Option(8000, "--port"),
    home: Path | None = typer.Option(None, "--home", envvar="CODEGRAPH_HOME", help="Where projects, indexes and clones live (default ~/.codegraph)"),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the UI in your browser"),
    daily_usd: float = typer.Option(5.0, "--daily-usd", envvar="CODEGRAPH_UI_DAILY_USD", min=0, help="Stop using paid models after this much per day (UTC); 0 = no cap"),
) -> None:
    """Start the web UI: add projects by folder path or Git URL, then ask, explore and review findings."""
    from codegraph.webui.app import serve_ui

    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo("Warning: the UI only answers requests addressed to localhost; binding elsewhere is not supported.", err=True)
    url = f"http://127.0.0.1:{port}/"
    typer.echo(f"CodeGraph UI on {url}  (Ctrl+C to stop)")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    serve_ui(host=host, port=port, home=home, daily_usd=daily_usd)


@app.command()
def mcp(db: Path | None = DbOpt) -> None:
    """Serve the index as a read-only MCP server over stdio (for Claude Code, Cursor, ...)."""
    from codegraph.mcp_server import serve

    path = _db(db)
    if not path.exists():
        typer.echo(f"No index at {path}.", err=True)
        raise typer.Exit(2)
    serve(path)


@app.command(name="eval-trace",context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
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


def main() -> None:
    # A project-local .env (gitignored) can hold provider settings; it never overrides real env vars.
    from codegraph.answer.llm import load_dotenv

    load_dotenv(os.environ.get("CODEGRAPH_DOTENV", ".env"))
    # Click expands wildcards in arguments on Windows; globs like `--exclude "tests/*"` must reach us intact.
    try:
        app(windows_expand_args=False)
    except IndexOutdated as exc:
        typer.echo(str(exc), err=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
