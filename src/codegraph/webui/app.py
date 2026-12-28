"""FastAPI app for the local web UI.

    codegraph ui            # http://127.0.0.1:8000

Security model (this server can clone repositories and read local folders, so it must only take
orders from the person at this machine):

* binds to 127.0.0.1 by default;
* rejects requests whose Host header is not localhost / 127.0.0.1 / ::1 (blocks DNS rebinding);
* state-changing requests must carry the `X-CodeGraph-UI: 1` header, which a cross-site page cannot
  send without a CORS preflight this server never approves (blocks CSRF);
* the model used by /ask is chosen from a server-side allowlist, never an arbitrary URL from the page;
* live updates use Server-Sent Events: GET /api/events (projects) and POST .../ask/stream (answers);
* repository text is returned as data; the bundled page renders it with textContent, never as HTML.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from codegraph.webui.projects import ProjectError, ProjectRegistry

STATIC = Path(__file__).parent / "static"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1", "testserver"}
Confidence = Literal["exact", "import", "inherited", "inferred", "implicit", "heuristic"]


def _hostname(host_header: str) -> str:
    """'127.0.0.1:8000' -> '127.0.0.1', '[::1]:8000' -> '[::1]', 'localhost' -> 'localhost'."""
    h = host_header.strip().lower()
    if h.startswith("["):
        return h.split("]", 1)[0] + "]"
    return h.split(":", 1)[0]


class NewProject(BaseModel):
    source_type: Literal["path", "git"]
    path: str | None = Field(None, max_length=1000)
    url: str | None = Field(None, max_length=500)
    branch: str | None = Field(None, max_length=100)
    name: str | None = Field(None, max_length=80)
    embed: bool = False
    exclude: list[str] = Field(default_factory=list, max_length=5000)  # folders to leave out (path projects)


class PreviewBody(BaseModel):
    path: str = Field(min_length=1, max_length=1000)


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    llm: str = Field("none", max_length=100)
    budget_tokens: int = Field(6000, ge=500, le=30000)


def available_models() -> list[dict]:
    """Model choices offered by the UI: only providers that are configured on this machine."""
    from codegraph.answer.llm import gemini_uses_vertex, load_gemini_key

    models = [{"id": "none", "label": "No model (ranked, cited code)"}]
    if gemini_uses_vertex() or load_gemini_key():
        names = os.environ.get("CODEGRAPH_UI_GEMINI_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-pro-preview")
        models += [{"id": f"gemini:{n.strip()}", "label": f"Gemini · {n.strip()}"} for n in names.split(",") if n.strip()]
    if os.environ.get("ANTHROPIC_API_KEY"):
        models.append({"id": "anthropic", "label": "Claude · claude-opus-5-5"})
    return models


class _ProjectState:
    """Open index + QA pipeline for one project, rebuilt whenever the project is re-indexed."""

    def __init__(self, db: str, generation: int) -> None:
        from codegraph.answer.pipeline import CodeGraphQA
        from codegraph.queries import GraphQueries
        from codegraph.retrieval.embed import get_embedder
        from codegraph.store import Store

        self.generation = generation
        self.lock = threading.Lock()
        self.store = Store(db, check_same_thread=False)
        self.q = GraphQueries(self.store)
        self.qa = CodeGraphQA(self.store, get_embedder(self.store.get_meta("embed_model")), None)

    def close(self) -> None:
        with self.lock:  # let a running query or answer finish first
            self.store.close()


class _Cancelled(Exception):
    """The browser went away or pressed Stop."""


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
HEARTBEAT_S = 15.0


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def project_events(reg: ProjectRegistry, poll_s: float = 0.2) -> AsyncIterator[str]:
    """The full project list, now and after every change. Indexing progress is coalesced to one event per tick."""
    seen, last = None, time.monotonic()
    while True:
        version = reg.version
        if version != seen:
            seen, last = version, time.monotonic()
            yield sse("projects", reg.snapshot())
        elif time.monotonic() - last > HEARTBEAT_S:
            last = time.monotonic()
            yield ": keep-alive\n\n"
        await asyncio.sleep(poll_s)


async def answer_events(work: Callable[[Callable[[str, dict], None]], None]) -> AsyncIterator[str]:
    """Run `work(emit)` on a thread and yield what it emits. Closing the stream makes the next emit raise."""
    loop, queue, cancelled = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

    def emit(kind: str, data: dict) -> None:
        if cancelled.is_set():
            raise _Cancelled
        loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

    def run() -> None:
        try:
            work(emit)
            emit("done", {})
        except _Cancelled:
            pass
        except Exception as exc:  # noqa: BLE001 - never leave the page waiting
            if not loop.is_closed():  # closed: the server is shutting down
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"detail": f"{type(exc).__name__}: {exc}"}))
                loop.call_soon_threadsafe(queue.put_nowait, ("done", {}))

    threading.Thread(target=run, name="codegraph-ask", daemon=True).start()
    try:
        while True:
            try:
                kind, data = await asyncio.wait_for(queue.get(), HEARTBEAT_S)
            except TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if kind == "done":
                return
            yield sse(kind, data)
    finally:
        cancelled.set()


def create_ui_app(home: Path | None = None, registry: ProjectRegistry | None = None, daily_usd: float = 5.0):
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    from codegraph.routing.guard import BudgetExceeded, TenantBudget, billed_usd
    from codegraph.store import IndexOutdated, Store

    reg = registry or ProjectRegistry(home)
    spend = TenantBudget(Store(reg.home / "usage.db", check_same_thread=False), daily_usd, rate_per_min=60) if daily_usd else None
    states: dict[str, _ProjectState] = {}
    states_lock = threading.Lock()
    app = FastAPI(title="CodeGraph UI", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if _hostname(request.headers.get("host", "")) not in _LOCAL_HOSTS:
            return JSONResponse({"detail": "CodeGraph UI only answers on localhost."}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-codegraph-ui") != "1":
            return JSONResponse({"detail": "Missing X-CodeGraph-UI header."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        return response

    def ready_state(pid: str) -> _ProjectState:
        return open_state(pid, pid)

    def ask_state(pid: str) -> _ProjectState:
        # Its own connection and lock: a model answer takes seconds, and browsing must not wait for it.
        return open_state(pid, f"{pid}:ask")

    def open_state(pid: str, key: str) -> _ProjectState:
        p = reg.get(pid)
        if p is None:
            raise HTTPException(404, "Unknown project")
        if p.status != "ready" and p.generation == 0:
            raise HTTPException(409, f"Project is {p.status}: {p.message}")
        with states_lock:
            st = states.get(key)
            if st is None or st.generation != p.generation:
                if st is not None:
                    threading.Thread(target=st.close, daemon=True).start()
                try:
                    st = states[key] = _ProjectState(p.db, p.generation)
                except IndexOutdated as exc:
                    states.pop(key, None)
                    raise HTTPException(409, "CodeGraph was updated since this project was indexed. Re-index it to continue.") from exc
            return st

    def resolve(st: _ProjectState, name: str) -> str:
        hits = st.q.lookup(name)
        if not hits:
            raise HTTPException(404, f"No symbol matches {name!r}")
        return hits[0].qname

    # ---- page ---------------------------------------------------------------------------------------
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    # ---- projects -----------------------------------------------------------------------------------
    @app.get("/api/models")
    def models() -> list[dict]:
        return available_models()

    @app.post("/api/preview")
    def preview_folder(body: PreviewBody) -> dict:
        try:
            return reg.preview(body.path)
        except ProjectError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/projects")
    def list_projects() -> list[dict]:
        return reg.snapshot()

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        return StreamingResponse(project_events(reg), media_type="text/event-stream", headers=SSE_HEADERS)

    @app.post("/api/projects", status_code=201)
    def add_project(body: NewProject) -> dict:
        try:
            if body.source_type == "path":
                if not body.path:
                    raise ProjectError("Enter a folder path.")
                p = reg.add_path(body.path, body.name, body.embed, body.exclude)
            else:
                if not body.url:
                    raise ProjectError("Enter a Git URL.")
                p = reg.add_git(body.url, body.branch, body.name, body.embed)
        except ProjectError as exc:
            raise HTTPException(400, str(exc)) from exc
        return p.public()

    @app.get("/api/projects/{pid}")
    def get_project(pid: str) -> dict:
        p = reg.get(pid)
        if p is None:
            raise HTTPException(404, "Unknown project")
        return p.public()

    @app.post("/api/projects/{pid}/reindex")
    def reindex(pid: str) -> dict:
        try:
            return reg.reindex(pid).public()
        except KeyError as exc:
            raise HTTPException(404, "Unknown project") from exc
        except ProjectError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/projects/{pid}", status_code=204)
    def delete_project(pid: str) -> None:
        if reg.busy(pid):
            raise HTTPException(409, "Wait for indexing to finish before removing the project.")
        with states_lock:
            open_states = [states[k] for k in (pid, f"{pid}:ask") if k in states]
            for st in open_states:
                if not st.lock.acquire(timeout=2):
                    raise HTTPException(409, "An answer is still being written for this project. Stop it first.")
                st.lock.release()
            for st in open_states:
                st.close()
            states.pop(pid, None)
            states.pop(f"{pid}:ask", None)
        try:
            reg.remove(pid)
        except KeyError as exc:
            raise HTTPException(404, "Unknown project") from exc

    # ---- per-project queries ------------------------------------------------------------------------
    @app.get("/api/projects/{pid}/stats")
    def stats(st: _ProjectState = Depends(ready_state)) -> dict:
        with st.lock:
            return st.q.stats()

    @app.get("/api/projects/{pid}/symbols")
    def symbols(q: str, st: _ProjectState = Depends(ready_state)) -> list[dict]:
        with st.lock:
            hits = st.q.lookup(q) or st.q.search(q)
        return [asdict(h) | {"citation": h.citation} for h in hits[:50]]

    @app.get("/api/projects/{pid}/search")
    def search(q: str, k: int = 15, st: _ProjectState = Depends(ready_state)) -> list[dict]:
        with st.lock:
            hits = st.qa.retriever.search(q, k=max(1, min(k, 50)))
        return [{"qname": h.key, "kind": h.doc.kind, "citation": f"{h.doc.path}:{h.doc.start_line}"} for h in hits]

    @app.get("/api/projects/{pid}/symbol")
    def symbol(name: str, st: _ProjectState = Depends(ready_state)) -> dict:
        with st.lock:
            qname = resolve(st, name)
            row = st.store.conn.execute(
                "SELECT qname, kind, path, start_line, end_line, signature, docstring FROM symbols WHERE qname = ?", (qname,)
            ).fetchone()
            return {**dict(row), "source": st.q.source(qname, max_lines=400),
                    "callers": [asdict(e) | {"citation": e.citation} for e in st.q.callers(qname)][:300],
                    "callees": [asdict(e) | {"citation": e.citation} for e in st.q.callees(qname)][:300]}

    @app.get("/api/projects/{pid}/impact")
    def impact(name: str, depth: int = 3, min_confidence: Confidence = "heuristic",
               st: _ProjectState = Depends(ready_state)) -> dict:
        with st.lock:
            qname = resolve(st, name)
            hits = st.q.impact(qname, max(1, min(depth, 6)), min_confidence)
        return {"symbol": qname, "affected": [asdict(h) for h in hits[:500]]}

    @app.get("/api/projects/{pid}/findings")
    def findings(st: _ProjectState = Depends(ready_state)) -> list[dict]:
        with st.lock:
            return st.q.findings()

    def answer(st: _ProjectState, body: AskBody, on_event=None) -> dict:
        from codegraph.answer.llm import LLMRefusal, get_llm, interactive

        with st.lock:
            try:
                st.qa.llm = None if body.llm == "none" else interactive(get_llm(body.llm))
                if spend is not None and st.qa.llm is not None:
                    spend.check("ui")
                st.qa.budget_tokens = body.budget_tokens
                ans = st.qa.ask(body.question, on_event)
                if spend is not None and ans.usage:
                    tokens = ans.usage["input_tokens"], ans.usage["output_tokens"]
                    spend.record("ui", *tokens, billed_usd(ans.model or "", *tokens))
                return ans.as_dict()
            except _Cancelled:
                raise
            except BudgetExceeded as exc:
                raise HTTPException(429, f"Model use is paused: {exc}. Choose \"No model\", or start with a higher --daily-usd.") from exc
            except LLMRefusal as exc:
                raise HTTPException(422, f"The model declined: {exc}") from exc
            except Exception as exc:  # noqa: BLE001 - surface provider/auth errors to the user
                raise HTTPException(502, f"{type(exc).__name__}: {exc}") from exc
            finally:
                st.qa.llm = None

    def check_model(body: AskBody) -> None:
        if body.llm not in {m["id"] for m in available_models()}:
            raise HTTPException(400, "That model is not configured on this machine.")

    @app.post("/api/projects/{pid}/ask")
    def ask(body: AskBody, st: _ProjectState = Depends(ask_state)) -> dict:
        check_model(body)
        return answer(st, body)

    @app.post("/api/projects/{pid}/ask/stream")
    async def ask_stream(body: AskBody, st: _ProjectState = Depends(ask_state)) -> StreamingResponse:
        """Server-Sent Events: stage, evidence and draft while working, then one `answer` or `error`."""
        check_model(body)

        def work(emit) -> None:
            try:
                emit("answer", answer(st, body, emit))
            except HTTPException as exc:
                emit("error", {"detail": exc.detail})

        return StreamingResponse(answer_events(work), media_type="text/event-stream", headers=SSE_HEADERS)

    return app


def serve_ui(host: str = "127.0.0.1", port: int = 8000, home: Path | None = None, daily_usd: float = 5.0) -> None:
    import uvicorn

    # Event streams stay open for as long as a tab does: do not let them hold up Ctrl+C.
    uvicorn.run(create_ui_app(home, daily_usd=daily_usd), host=host, port=port, timeout_graceful_shutdown=1)
