"""30-day traffic replay with injected failure modes: the evaluation harness for the drift monitor.

This is a *simulation of telemetry*, not of the answering system: per-answer quality signals are
drawn from baseline distributions, and each failure mode changes the specific signals that failure
would change in production. What it measures is the detector: does each failure produce the
right alert, how fast, and does a harmless topic shift stay quiet?

Questions are real text from topic templates over an HTTP-client codebase, embedded with the same
embedder interface the sink uses, so query drift is measured on actual embeddings.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass

import numpy as np

from codegraph.observe.drift import Alert, DriftConfig, DriftMonitor
from codegraph.observe.events import TelemetryEvent, redact_query
from codegraph.retrieval.embed import Embedder, HashEmbedder

DAY = 86400.0

TOPICS: dict[str, tuple[list[str], list[str]]] = {
    "redirects": (["How does the client follow {} redirects?", "Where is the {} redirect method chosen?",
                   "Why are headers stripped on {} redirects?"], ["301", "cross-origin", "https", "relative", "POST"]),
    "auth": (["How does {} authentication build its header?", "Where is the {} auth flow retried?",
              "How are {} credentials loaded?"], ["basic", "digest", "netrc", "token", "bearer"]),
    "proxies": (["How are {} proxy settings applied?", "Where does the client pick a {} proxy transport?"],
                ["environment", "socks", "https", "per-host", "NO_PROXY"]),
    "multipart": (["How are {} multipart fields encoded?", "Where is the {} multipart boundary computed?"],
                  ["file", "form", "unicode", "streaming", "explicit"]),
    "decoding": (["How are {} encoded response bodies decoded?", "Where is the {} decoder selected?"],
                 ["gzip", "brotli", "zstd", "deflate", "chunked"]),
    "urls": (["How is a {} URL parsed?", "Where are {} query params merged?", "How is a {} URL joined?"],
             ["relative", "IDNA", "percent-encoded", "absolute", "base"]),
    "cookies": (["How are {} cookies stored and sent?", "Where are {} cookies merged into requests?"],
                ["session", "domain", "secure", "expired", "per-request"]),
    "timeouts": (["How are {} timeouts configured?", "What happens on a {} timeout?"],
                 ["connect", "read", "write", "pool", "default"]),
    "transports": (["How does the {} transport handle a request?", "Where is the {} transport mounted?"],
                   ["WSGI", "ASGI", "mock", "HTTP", "async"]),
    "streaming": (["How are {} response streams iterated?", "Where is the {} stream closed?"],
                  ["byte", "text", "line", "raw", "async"]),
}
NEW_TOPICS: dict[str, tuple[list[str], list[str]]] = {  # rare in reference traffic; benign shift target
    "http2": (["How is {} HTTP/2 negotiated?", "Where are {} HTTP/2 streams multiplexed?"],
              ["ALPN", "h2c", "connection", "priority", "flow-control"]),
    "events": (["How are {} event hooks invoked?", "Where do {} hooks run on redirects?"],
               ["request", "response", "async", "logging", "tracing"]),
}
OUT_OF_SCOPE = (["How do I configure {} in Spring Boot?", "What is the {} annotation in Java?",
                 "How do I tune the {} JVM garbage collector?"], ["actuator", "Autowired", "G1", "Kafka", "Hibernate"])

MODES = [
    "weaker_model", "prompt_regression", "stale_index", "embedding_swap", "router_miscalibration",
    "cache_threshold_too_low", "benign_topic_shift", "out_of_scope_surge", "latency_regression", "injection_repo",
]
# mode -> acceptable (severity, kind) alerts
EXPECTED: dict[str, set[tuple[str, str]]] = {
    "weaker_model": {("page", "regression"), ("page", "shift_with_quality_impact")},
    "prompt_regression": {("page", "regression"), ("page", "shift_with_quality_impact")},
    "stale_index": {("warn", "index_age_h")},
    "embedding_swap": {("page", "regression"), ("page", "shift_with_quality_impact")},
    "router_miscalibration": {("warn", "frontier_share")},
    "cache_threshold_too_low": {("warn", "cache_hit_rate")},
    "benign_topic_shift": {("info", "topic_shift")},
    "out_of_scope_surge": {("page", "shift_with_quality_impact")},
    "latency_regression": {("warn", "latency_p95_s")},
    "injection_repo": {("security", "withheld_per_answer")},
}


@dataclass
class Baseline:
    per_day: int = 300
    graph_share: float = 0.30
    cache_share: float = 0.12
    frontier_share: float = 0.40
    p_unknown: float = 0.01
    p_invalid_cite: float = 0.004
    p_uncited: float = 0.08
    p_abstain: float = 0.03
    withheld_rate: float = 0.02
    reindex_every_h: float = 6.0


def _text(rng: np.random.Generator, topic: tuple[list[str], list[str]]) -> str:
    templates, slots = topic
    return templates[rng.integers(len(templates))].format(slots[rng.integers(len(slots))])


def generate(mode: str | None, days: int = 30, onset_day: float = 15.0, seed: int = 0, base: Baseline | None = None):
    """Return (events, question texts, onset_ts). `mode=None` is a clean run."""
    b = base or Baseline()
    rng = np.random.default_rng(seed)
    t0 = 1_800_000_000.0
    onset = t0 + onset_day * DAY + rng.uniform(0, DAY)
    events: list[TelemetryEvent] = []
    texts: list[str] = []
    topics = list(TOPICS.values())
    new_topics = list(NEW_TOPICS.values())
    # Arrivals: non-homogeneous Poisson with a diurnal cycle (trough at 30% of peak).
    t = t0
    end = t0 + days * DAY
    peak = b.per_day / DAY / 0.65
    while True:
        t += rng.exponential(1 / peak)
        if t >= end:
            break
        hour = ((t - t0) / 3600) % 24
        if rng.random() > 0.3 + 0.7 * (0.5 + 0.5 * math.sin((hour - 9) / 24 * 2 * math.pi)):
            continue
        active = mode is not None and t >= onset
        # ---- question
        out_of_scope = active and mode == "out_of_scope_surge" and rng.random() < 0.35
        if out_of_scope:
            q = _text(rng, OUT_OF_SCOPE)
        elif active and mode == "benign_topic_shift" and rng.random() < 0.45:
            q = _text(rng, new_topics[rng.integers(len(new_topics))])
        elif rng.random() < 0.02:
            q = _text(rng, new_topics[rng.integers(len(new_topics))])
        else:
            q = _text(rng, topics[rng.integers(len(topics))])
        # ---- parameters under the active failure
        p_unknown, p_invalid, p_uncited, p_abstain = b.p_unknown, b.p_invalid_cite, b.p_uncited, b.p_abstain
        frontier_share, cache_share, withheld = b.frontier_share, b.cache_share, b.withheld_rate
        cite_lambda, local_lat = 5.0, 2.0
        reindex_age = rng.uniform(0, b.reindex_every_h * 3600)
        if active:
            if mode == "weaker_model":
                p_unknown, p_invalid = 0.06, 0.02
            elif mode == "prompt_regression":
                cite_lambda, p_uncited = 0.8, 0.6
            elif mode == "stale_index":
                reindex_age = t - onset + rng.uniform(0, b.reindex_every_h * 3600)
                p_unknown = min(0.04, b.p_unknown + (t - onset) / DAY * 0.004)
            elif mode == "embedding_swap":
                p_abstain, p_unknown = 0.15, 0.025
            elif mode == "router_miscalibration":
                frontier_share, p_unknown = 0.05, 0.014
            elif mode == "cache_threshold_too_low":
                cache_share = 0.40
            elif mode == "latency_regression":
                local_lat = 6.0
            elif mode == "injection_repo":
                withheld = 0.6
        if out_of_scope:
            p_abstain, p_unknown = 0.7, 0.05
        # ---- event
        u = rng.random()
        if u < cache_share:
            e = TelemetryEvent(t, q, "cache", "explain", cache_hit=True, latency_s=float(rng.lognormal(math.log(0.05), 0.3)))
        elif u < cache_share + b.graph_share * (1 - cache_share):
            e = TelemetryEvent(t, q, "graph", "callers", latency_s=float(rng.lognormal(math.log(0.15), 0.3)))
        else:
            tier = "frontier" if rng.random() < frontier_share else "local"
            ids = int(rng.poisson(6)) + 1
            cites = int(rng.poisson(cite_lambda)) + (0 if mode == "prompt_regression" and active else 1)
            sents = int(rng.poisson(6)) + 1
            unknown = int(rng.binomial(ids, p_unknown))
            invalid = int(rng.binomial(cites, p_invalid)) if cites else 0
            lat = rng.lognormal(math.log(4.0 if tier == "frontier" else local_lat), 0.35)
            in_tok, out_tok = int(rng.normal(6000, 800)), int(rng.normal(400, 80))
            cost = (in_tok * 4 + out_tok * 20) / 1e6 if tier == "frontier" else 0.0008
            e = TelemetryEvent(
                t, q, "llm", "explain", model="claude-opus-5-5" if tier == "frontier" else "qwen2.5-coder-7b", tier=tier,
                verified=unknown == 0 and invalid == 0, identifiers=ids, unknown_identifiers=unknown,
                citations=cites, invalid_citations=invalid, sentences=sents,
                uncited_sentences=int(rng.binomial(sents, p_uncited)), abstained=bool(rng.random() < p_abstain),
                evidence_tokens=in_tok, withheld_spans=int(rng.poisson(withheld)),
                input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost, latency_s=float(lat),
            )
        e.index_age_s = reindex_age
        events.append(e)
        texts.append(q)
    return events, texts, onset


def embed_texts(texts: list[str], embedder: Embedder) -> np.ndarray:
    uniq = sorted(set(texts))
    vecs = embedder.embed_documents(uniq)
    lookup = {t: vecs[i] for i, t in enumerate(uniq)}
    return np.stack([lookup[t] for t in texts]).astype(np.float32)


@dataclass
class ScenarioResult:
    mode: str
    detected: bool
    ttd_h: float | None
    first_alert: str | None
    false_pages: int  # page alerts before onset, or any page in the benign scenario
    alerts_after_onset: list[str]


def run_scenario(mode: str | None, seed: int = 0, config: DriftConfig | None = None,
                 embedder: Embedder | None = None, days: int = 30) -> tuple[ScenarioResult, list[Alert]]:
    events, texts, onset = generate(mode, days=days, seed=seed)
    qv = embed_texts(texts, embedder or HashEmbedder())
    _, alerts = DriftMonitor(config).analyze(events, qv)
    window_s = (config or DriftConfig()).window_h * 3600
    before = [a for a in alerts if a.window_start + window_s <= onset] if mode else alerts
    after = [a for a in alerts if a.window_start + window_s > onset] if mode else []
    false_pages = sum(a.severity == "page" for a in before)
    if mode == "benign_topic_shift":
        false_pages += sum(a.severity == "page" for a in after)
    hit = next((a for a in after if (a.severity, a.kind) in EXPECTED.get(mode or "", set())), None)
    ttd = (hit.window_start + window_s - onset) / 3600 if hit else None
    return ScenarioResult(
        mode or "clean", hit is not None, round(ttd, 1) if ttd is not None else None,
        f"{hit.severity}:{hit.kind}" if hit else None, false_pages,
        sorted({f"{a.severity}:{a.kind}" for a in after}),
    ), alerts


def evaluate(seeds: tuple[int, ...] = (0, 1, 2), config: DriftConfig | None = None, embedder: Embedder | None = None) -> dict:
    rows: list[ScenarioResult] = []
    clean_alerts = 0
    clean_pages = 0
    for seed in seeds:
        res, alerts = run_scenario(None, seed, config, embedder)
        clean_alerts += len(alerts)
        clean_pages += res.false_pages
        for mode in MODES:
            rows.append(run_scenario(mode, seed, config, embedder)[0])
    by_mode = {}
    for mode in MODES:
        rs = [r for r in rows if r.mode == mode]
        ttds = [r.ttd_h for r in rs if r.ttd_h is not None]
        by_mode[mode] = {
            "detected": f"{sum(r.detected for r in rs)}/{len(rs)}",
            "median_ttd_h": statistics.median(ttds) if ttds else None,
            "false_pages": sum(r.false_pages for r in rs),
            "alert_kinds_after_onset": sorted({k for r in rs for k in r.alerts_after_onset}),
        }
    det = [r for r in rows]
    ttd_all = [r.ttd_h for r in det if r.ttd_h is not None]
    clean_days = 30 * len(seeds)
    return {
        "seeds": list(seeds),
        "scenarios": len(rows),
        "detection_rate": round(sum(r.detected for r in det) / len(det), 3),
        "median_ttd_h": statistics.median(ttd_all) if ttd_all else None,
        "false_pages_total": sum(r.false_pages for r in rows) + clean_pages,
        "clean_runs": {"alerts_per_30_days": round(clean_alerts / len(seeds), 2), "pages": clean_pages},
        "clean_alerts_per_day": round(clean_alerts / clean_days, 3),
        "by_mode": by_mode,
    }


def measure_overhead(n: int = 5000) -> dict:
    """Request-path cost of telemetry: redacting the question + enqueueing the event.

    Embedding the question and writing to SQLite happen on the background thread."""
    import tempfile
    from pathlib import Path

    from codegraph.observe.sink import TelemetrySink

    events, _, _ = generate(None, days=30, seed=7)
    events = (events * (n // len(events) + 1))[:n]
    with tempfile.TemporaryDirectory() as d:
        sink = TelemetrySink(Path(d) / "t.db", HashEmbedder())
        lat = []
        for e in events:
            t = time.perf_counter_ns()
            e.question = redact_query(e.question)  # the synchronous part of event_from_answer
            sink.record(e)
            lat.append(time.perf_counter_ns() - t)
        t = time.perf_counter()
        sink.flush()
        drain = time.perf_counter() - t
        sink.close()
    lat.sort()
    return {
        "n": n,
        "record_p50_us": round(lat[n // 2] / 1000, 2),
        "record_p99_us": round(lat[int(n * 0.99)] / 1000, 2),
        "background_drain_s": round(drain, 2),
    }
