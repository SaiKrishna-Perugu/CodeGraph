"""HTTP API (FastAPI): the same read-only capabilities as the CLI and MCP server, plus `/v1/ask`.

    codegraph serve --db graph.db [--llm anthropic] [--telemetry telemetry.db] [--port 8000]

Auth: if CODEGRAPH_API_KEYS is set ("tenant1:key1,tenant2:key2"), every /v1 call needs
`X-API-Key`; the tenant name drives per-tenant spend caps (CODEGRAPH_DAILY_USD). Without keys the
server only starts on localhost, unless CODEGRAPH_ALLOW_NO_AUTH=1 says that is intended. The model
is chosen by the operator at startup, never by the request.

Concurrency: lookups share one connection. Answers run on their own small pool, each worker with
its own connection, so a slow model never holds up lookups or the health check.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from codegraph.answer.llm import describe_failure, get_llm, interactive
from codegraph.answer.pipeline import CodeGraphQA
from codegraph.queries import GraphQueries

from pydantic import BaseModel, Field  # noqa: E402 - pydantic ships with the `server` extra (FastAPI)

Confidence = Literal["exact", "import", "inherited", "inferred", "implicit", "heuristic"]


class AskBody(BaseModel):
    # Module level: with postponed annotations FastAPI must be able to resolve the model by name.
    question: str = Field(min_length=3, max_length=2000)
    budget_tokens: int = Field(6000, ge=500, le=30000)
from codegraph.retrieval.embed import get_embedder
from codegraph.store import Store

log = logging.getLogger("codegraph")
ASK_WORKERS = 4  # answers written at the same time
ASK_QUEUE = 16  # more may wait; beyond that callers get 503 instead of an endless wait


def _parse_keys(raw: str | None) -> dict[str, str]:
    """"tenant:key,..." -> {key: tenant}. Anything malformed is an error: ignoring it would switch auth off."""
    keys: dict[str, str] = {}
    if not (raw or "").strip():
        return keys
    for n, item in enumerate(raw.split(","), 1):
        tenant, sep, key = (x.strip() for x in item.partition(":"))
        if not (sep and tenant and key):  # never print the item: it may be a key
            raise ValueError(f"CODEGRAPH_API_KEYS: entry {n} is not in the form tenant:key")
        if key in keys:
            raise ValueError(f"CODEGRAPH_API_KEYS: entry {n} repeats a key")
        keys[key] = tenant
    return keys


def check_exposure(host: str, keys: dict[str, str], allow_no_auth: bool) -> None:
    if not keys and not allow_no_auth and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Refusing to serve on {host} without API keys: anyone who can reach it could read the code. "
                         'Set CODEGRAPH_API_KEYS="tenant:key", or CODEGRAPH_ALLOW_NO_AUTH=1 if access is limited another way.')


class ModelFailure(Exception):
    """A model call failed (as opposed to a bug in this server)."""


class _Model:
    """Marks errors that come from the model provider."""

    def __init__(self, llm) -> None:
        self.llm, self.name = llm, llm.name

    def complete(self, system: str, user: str, max_tokens: int = 4000):
        try:
            return self.llm.complete(system, user, max_tokens)
        except Exception as exc:
            raise ModelFailure from exc


class _AnswerPool:
    """Runs answers on worker threads that each own a connection and search index."""

    def __init__(self, make_qa, workers: int = ASK_WORKERS, queue: int = ASK_QUEUE) -> None:
        self._make_qa, self._local, self._all = make_qa, threading.local(), []
        self._slots = threading.BoundedSemaphore(workers + queue)
        self._executor = ThreadPoolExecutor(workers, thread_name_prefix="codegraph-ask")

    def _run(self, question: str, budget_tokens: int):
        qa = getattr(self._local, "qa", None)
        if qa is None:
            qa = self._local.qa = self._make_qa()
            self._all.append(qa)
        qa.budget_tokens = budget_tokens
        return qa.ask(question)

    def submit(self, work):
        """`work(run)` on a worker, where run(question, budget_tokens) answers. None when the queue is full."""
        if not self._slots.acquire(blocking=False):
            return None
        future = self._executor.submit(work, self._run)
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        for qa in self._all:
            qa.store.close()


def create_app(db: str | Path, llm_spec: str | None = None, telemetry: str | Path | None = None,
               api_keys: str | None = None, daily_usd: float | None = None, otel: str | None = None):
    from fastapi import Depends, FastAPI, Header, HTTPException, Query
    from fastapi.responses import JSONResponse

    keys = _parse_keys(api_keys if api_keys is not None else os.environ.get("CODEGRAPH_API_KEYS"))
    store = Store(db, check_same_thread=False)
    lock = threading.Lock()  # one SQLite connection; FastAPI runs sync handlers on a thread pool
    q = GraphQueries(store)
    embedder = get_embedder(store.get_meta("embed_model"))
    llm = interactive(get_llm(llm_spec)) if llm_spec else None
    sink = None
    if telemetry:
        from codegraph.observe.sink import TelemetrySink

        sink = TelemetrySink(telemetry, embedder)
    budget = None
    if daily_usd:
        from codegraph.routing.guard import TenantBudget, warn_if_unpriced

        budget_store = Store(db, check_same_thread=False)  # not the lookup connection: other threads commit on it
        budget = TenantBudget(budget_store, daily_usd)
        if llm is not None:
            warn_if_unpriced(llm.name)
    emitter = None
    if otel:  # "otlp" reads OTEL_EXPORTER_OTLP_ENDPOINT; "console" prints spans
        from codegraph.observe.sink import setup_otel

        emitter = setup_otel(otel)
    qa = CodeGraphQA(store, embedder, None)  # search only
    answers = _AnswerPool(lambda: CodeGraphQA(
        Store(db, check_same_thread=False), embedder, _Model(llm) if llm is not None else None, telemetry=sink, otel=emitter))

    @asynccontextmanager
    async def lifespan(_app):
        yield
        answers.close()
        if sink is not None:
            sink.close()  # flush telemetry on shutdown

    app = FastAPI(title="CodeGraph", version="0.1.0", lifespan=lifespan,
                  description="Call-graph-grounded code Q&A with path:line citations.")

    def tenant(x_api_key: str | None = Header(default=None)) -> str:
        if not keys:
            return "default"
        given = (x_api_key or "").encode()
        found = [name for key, name in keys.items() if hmac.compare_digest(key.encode(), given)]
        if not found:
            raise HTTPException(401, "missing or invalid X-API-Key")
        return found[0]

    def resolve(name: str) -> str:
        hits = q.lookup(name)
        if not hits:
            raise HTTPException(404, f"no symbol matches {name!r}")
        return hits[0].qname

    @app.get("/health")
    def health() -> JSONResponse:
        with lock:
            files = store.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            indexed_at = store.get_meta("indexed_at")
        body = {"status": "ok" if files else "empty index", "indexed_at": indexed_at, "llm": getattr(llm, "name", None)}
        return JSONResponse(body, status_code=200 if files else 503)

    @app.get("/v1/stats")
    def stats(_: str = Depends(tenant)) -> dict:
        with lock:
            return q.stats()

    @app.get("/v1/symbols")
    def symbols(name: str = Query(min_length=1), _: str = Depends(tenant)) -> list[dict]:
        with lock:
            hits = q.lookup(name) or q.search(name)
        return [asdict(h) | {"citation": h.citation} for h in hits[:50]]

    @app.get("/v1/symbols/{name}/callers")
    def callers(name: str, min_confidence: Confidence = "heuristic", _: str = Depends(tenant)) -> dict:
        with lock:
            qname = resolve(name)
            return {"symbol": qname, "callers": [asdict(e) | {"citation": e.citation} for e in q.callers(qname, min_confidence)]}

    @app.get("/v1/symbols/{name}/callees")
    def callees(name: str, min_confidence: Confidence = "heuristic", _: str = Depends(tenant)) -> dict:
        with lock:
            qname = resolve(name)
            return {"symbol": qname, "callees": [asdict(e) | {"citation": e.citation} for e in q.callees(qname, min_confidence)]}

    @app.get("/v1/symbols/{name}/impact")
    def impact(name: str, depth: int = Query(3, ge=1, le=6), _: str = Depends(tenant)) -> dict:
        with lock:
            qname = resolve(name)
            return {"symbol": qname, "depth": depth, "affected": [asdict(h) for h in q.impact(qname, depth)]}

    @app.get("/v1/symbols/{name}/source")
    def source(name: str, _: str = Depends(tenant)) -> dict:
        with lock:
            qname = resolve(name)
            return {"symbol": qname, "source": q.source(qname, max_lines=300)}

    @app.get("/v1/search")
    def search(q_: str = Query(alias="q", min_length=2), k: int = Query(10, ge=1, le=50), _: str = Depends(tenant)) -> list[dict]:
        with lock:
            hits = qa.retriever.search(q_, k=k)
        return [{"symbol": h.key, "kind": h.doc.kind, "citation": f"{h.doc.path}:{h.doc.start_line}", "score": round(h.score, 5)}
                for h in hits]

    def answer(run, body: AskBody, who: str) -> dict:
        from codegraph.routing.guard import billed_usd

        ans = run(body.question, body.budget_tokens)
        if budget is not None and ans.usage:
            tokens = ans.usage["input_tokens"], ans.usage["output_tokens"]
            budget.record(who, *tokens, billed_usd(ans.model or "", *tokens))
        return ans.as_dict()

    @app.post("/v1/ask")
    async def ask(body: AskBody, who: str = Depends(tenant)) -> dict:
        from codegraph.routing.guard import BudgetExceeded

        if budget is not None and llm is not None:
            try:
                await asyncio.to_thread(budget.check, who)
            except BudgetExceeded as exc:
                raise HTTPException(429, str(exc)) from exc
        future = answers.submit(lambda run: answer(run, body, who))
        if future is None:
            raise HTTPException(503, "Too many answers are being written. Try again shortly.", headers={"Retry-After": "5"})
        try:
            return await asyncio.wrap_future(future)
        except ModelFailure as exc:
            log.error("model call failed", exc_info=exc.__cause__)
            status, message = describe_failure(exc.__cause__)
            raise HTTPException(status, message) from exc

    return app


def serve(db: str | Path, host: str = "127.0.0.1", port: int = 8000, **kwargs) -> None:
    import uvicorn

    keys = _parse_keys(kwargs.get("api_keys") or os.environ.get("CODEGRAPH_API_KEYS"))
    check_exposure(host, keys, os.environ.get("CODEGRAPH_ALLOW_NO_AUTH") == "1")
    uvicorn.run(create_app(db, **kwargs), host=host, port=port)
