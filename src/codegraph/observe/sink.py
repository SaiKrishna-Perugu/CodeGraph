"""Telemetry sinks.

`TelemetrySink` keeps the request path cheap: `record()` only appends to an in-memory queue; a
background thread embeds the (redacted) question and writes batches to SQLite. `OTelEmitter`
additionally emits one OpenTelemetry span per answer with GenAI semantic-convention attributes,
so the same events can flow to any OTLP backend (Grafana Tempo, Honeycomb, Datadog...).

Retention: `prune(days)` deletes events older than the TTL.
"""

from __future__ import annotations

import queue
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from codegraph.observe.events import TelemetryEvent
from codegraph.retrieval.embed import Embedder

_FIELDS = list(TelemetryEvent.__dataclass_fields__)
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    {", ".join(f"{f} {'TEXT' if f in ('question', 'route', 'intent', 'model', 'tier') else 'REAL'}" for f in _FIELDS)},
    embedder TEXT,
    qvec BLOB
);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
"""


class TelemetrySink:
    def __init__(self, path: str | Path, embedder: Embedder | None = None, batch: int = 64) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.batch = batch
        self._q: queue.Queue[TelemetryEvent | None] = queue.Queue()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self.dropped = 0
        self._worker = threading.Thread(target=self._run, name="codegraph-telemetry", daemon=True)
        self._worker.start()

    # ---- request path ---------------------------------------------------------------------------
    def record(self, event: TelemetryEvent) -> None:
        self._q.put(event)

    # ---- background -------------------------------------------------------------------------------
    def _run(self) -> None:
        stop = False
        while not stop:
            first = self._q.get()
            items: list[TelemetryEvent] = []
            if first is None:
                stop = True
            else:
                items.append(first)
            while not stop and len(items) < self.batch:
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop = True
                else:
                    items.append(nxt)
            if items:
                try:
                    self._write(items)
                except Exception:  # noqa: BLE001 - telemetry must never take the service down
                    self.dropped += len(items)
            for _ in range(len(items) + (1 if stop else 0)):
                self._q.task_done()

    def _write(self, items: list[TelemetryEvent]) -> None:
        vecs = (
            self.embedder.embed_documents([e.question for e in items]).astype(np.float32)
            if self.embedder is not None else [None] * len(items)
        )
        rows = []
        for e, v in zip(items, vecs):
            d = e.as_dict()
            rows.append([d[f] for f in _FIELDS] + [self.embedder.name if self.embedder else None,
                                                    v.tobytes() if v is not None else None])
        cols = ", ".join(_FIELDS + ["embedder", "qvec"])
        with self._lock:
            self._conn.executemany(
                f"INSERT INTO events({cols}) VALUES ({', '.join('?' * (len(_FIELDS) + 2))})", rows
            )
            self._conn.commit()

    # ---- control ------------------------------------------------------------------------------------
    def flush(self) -> None:
        self._q.join()

    def close(self) -> None:
        self._q.put(None)
        self._worker.join(timeout=30)
        self._conn.close()

    def prune(self, retention_days: float, now: float | None = None) -> int:
        cutoff = (now or time.time()) - retention_days * 86400
        with self._lock:
            n = self._conn.execute("DELETE FROM events WHERE ts < ?", (cutoff,)).rowcount
            self._conn.commit()
        return n


def load_events(path: str | Path, since: float | None = None) -> tuple[list[TelemetryEvent], np.ndarray | None]:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM events WHERE ts >= ? ORDER BY ts", (since or 0.0,)
    ).fetchall()
    conn.close()
    events = []
    for r in rows:
        d = {f: r[f] for f in _FIELDS}
        for b in ("verified", "abstained", "regenerated", "cache_hit"):
            d[b] = None if d[b] is None else bool(d[b])
        for i in ("identifiers", "unknown_identifiers", "citations", "invalid_citations", "sentences",
                  "uncited_sentences", "evidence_tokens", "withheld_spans", "input_tokens", "output_tokens"):
            d[i] = int(d[i] or 0)
        events.append(TelemetryEvent(**d))
    vecs = [r["qvec"] for r in rows]
    if rows and all(v is not None for v in vecs):
        return events, np.stack([np.frombuffer(v, dtype=np.float32) for v in vecs])
    return events, None


class OTelEmitter:
    """Emit one span per answer. Uses the globally configured TracerProvider (OTLP, console, ...)."""

    def __init__(self, tracer=None) -> None:
        if tracer is None:
            from opentelemetry import trace  # optional dependency: `pip install codegraph-rag[otel]`

            tracer = trace.get_tracer("codegraph")
        self.tracer = tracer

    def emit(self, e: TelemetryEvent) -> None:
        start_ns = int((e.ts - e.latency_s) * 1e9)
        span = self.tracer.start_span("codegraph.ask", start_time=start_ns)
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "anthropic" if (e.model or "").startswith("claude") else "openai",
            "gen_ai.response.model": e.model or "",
            "gen_ai.usage.input_tokens": e.input_tokens,
            "gen_ai.usage.output_tokens": e.output_tokens,
            "codegraph.route": e.route,
            "codegraph.intent": e.intent,
            "codegraph.tier": e.tier or "",
            "codegraph.cache_hit": e.cache_hit,
            "codegraph.verified": bool(e.verified),
            "codegraph.unknown_identifiers": e.unknown_identifiers,
            "codegraph.identifiers": e.identifiers,
            "codegraph.invalid_citations": e.invalid_citations,
            "codegraph.evidence_tokens": e.evidence_tokens,
            "codegraph.withheld_spans": e.withheld_spans,
            "codegraph.cost_usd": e.cost_usd,
        }
        span.set_attributes(attrs)
        span.end(end_time=int(e.ts * 1e9))


def setup_otel(mode: str) -> "OTelEmitter":
    """'console' prints spans; 'otlp' exports to $OTEL_EXPORTER_OTLP_ENDPOINT (needs the OTLP exporter package)."""
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    provider = TracerProvider(resource=Resource.create({"service.name": "codegraph"}))
    if mode == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    return OTelEmitter(trace.get_tracer("codegraph"))
