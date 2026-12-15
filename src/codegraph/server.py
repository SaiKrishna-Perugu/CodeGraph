"""HTTP API (FastAPI): the same read-only capabilities as the CLI and MCP server, plus `/v1/ask`.

    codegraph serve --db graph.db [--llm anthropic] [--telemetry telemetry.db] [--port 8000]

Auth: if CODEGRAPH_API_KEYS is set ("tenant1:key1,tenant2:key2"), every /v1 call needs
`X-API-Key`; the tenant name drives per-tenant spend caps (CODEGRAPH_DAILY_USD). The model is
chosen by the operator at startup, never by the request.
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from codegraph.answer.llm import get_llm
from codegraph.answer.pipeline import CodeGraphQA
from codegraph.queries import GraphQueries

from pydantic import BaseModel, Field  # noqa: E402 - pydantic ships with the `server` extra (FastAPI)

Confidence = Literal["exact", "import", "inherited", "inferred", "heuristic"]


class AskBody(BaseModel):
    # Module level: with postponed annotations FastAPI must be able to resolve the model by name.
    question: str = Field(min_length=3, max_length=2000)
    budget_tokens: int = Field(6000, ge=500, le=30000)
from codegraph.retrieval.embed import get_embedder
from codegraph.store import Store


def _parse_keys(raw: str | None) -> dict[str, str]:
    keys = {}
    for item in (raw or "").split(","):
        if ":" in item:
            tenant, key = item.split(":", 1)
            keys[key.strip()] = tenant.strip()
    return keys


def create_app(db: str | Path, llm_spec: str | None = None, telemetry: str | Path | None = None,
               api_keys: str | None = None, daily_usd: float | None = None, otel: str | None = None):
    from fastapi import Depends, FastAPI, Header, HTTPException, Query

    store = Store(db, check_same_thread=False)
    lock = threading.Lock()  # one SQLite connection; FastAPI runs sync handlers on a thread pool
    q = GraphQueries(store)
    embedder = get_embedder(store.get_meta("embed_model"))
    llm = get_llm(llm_spec) if llm_spec else None
    sink = None
    if telemetry:
        from codegraph.observe.sink import TelemetrySink

        sink = TelemetrySink(telemetry, embedder)
    budget = None
    if daily_usd:
        from codegraph.routing.guard import TenantBudget

        budget = TenantBudget(store, daily_usd)
    emitter = None
    if otel:  # "otlp" reads OTEL_EXPORTER_OTLP_ENDPOINT; "console" prints spans
        from codegraph.observe.sink import setup_otel

        emitter = setup_otel(otel)
    qa = CodeGraphQA(store, embedder, llm, telemetry=sink, otel=emitter)
    keys = _parse_keys(api_keys if api_keys is not None else os.environ.get("CODEGRAPH_API_KEYS"))

    @asynccontextmanager
    async def lifespan(_app):
        yield
        if sink is not None:
            sink.close()  # flush telemetry on shutdown

    app = FastAPI(title="CodeGraph", version="0.1.0", lifespan=lifespan,
                  description="Call-graph-grounded code Q&A with path:line citations.")

    def tenant(x_api_key: str | None = Header(default=None)) -> str:
        if not keys:
            return "default"
        if x_api_key not in keys:
            raise HTTPException(401, "missing or invalid X-API-Key")
        return keys[x_api_key]

    def resolve(name: str) -> str:
        hits = q.lookup(name)
        if not hits:
            raise HTTPException(404, f"no symbol matches {name!r}")
        return hits[0].qname

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "indexed_at": store.get_meta("indexed_at"), "llm": getattr(llm, "name", None)}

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

    @app.post("/v1/ask")
    def ask(body: AskBody, who: str = Depends(tenant)) -> dict:
        from codegraph.routing.guard import BudgetExceeded, cost_usd

        with lock:
            if budget is not None and llm is not None:
                try:
                    budget.check(who)
                except BudgetExceeded as exc:
                    raise HTTPException(429, str(exc)) from exc
            qa.budget_tokens = body.budget_tokens
            ans = qa.ask(body.question)
            if budget is not None and ans.usage:
                budget.record(who, ans.usage["input_tokens"], ans.usage["output_tokens"],
                              cost_usd(ans.model or "", ans.usage["input_tokens"], ans.usage["output_tokens"]))
        return ans.as_dict()

    return app


def serve(db: str | Path, host: str = "127.0.0.1", port: int = 8000, **kwargs) -> None:
    import uvicorn

    uvicorn.run(create_app(db, **kwargs), host=host, port=port)
