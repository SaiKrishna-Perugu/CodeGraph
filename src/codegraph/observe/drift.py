"""Window-based drift and quality-regression detection with alert triage.

Events are bucketed into fixed windows (default 6 h). The first `reference_days` define normal:

* Query drift: k-means (numpy) on reference query embeddings; each window's cluster histogram
  is compared with the reference histogram by PSI (0.1 = moderate, 0.25 = major shift by the
  usual rule of thumb). A permutation-free MMD^2 estimate is reported alongside as confirmation.
* Metrics: every window gets rates (hallucinated-symbol rate, citation validity, uncited share,
  abstention, latency p95, cost per answer, frontier share, cache hit rate, withheld spans...).
  Each is z-scored against the distribution of reference *windows* in its bad direction.

A breach must persist for `sustain` consecutive windows (default 2) before it alerts, and a fired
alert key stays quiet for `cooldown_h` hours. Triage then separates what users ask from how well
the system answers:

    quality breach, no drift  -> PAGE  "regression"       (something changed in the system)
    quality breach + drift    -> PAGE  "shift with quality impact"
    drift only                -> INFO  "topic shift"       (users ask about new things; check index coverage)
    ops/cost breach           -> WARN  (latency, cost, route mix, cache behaviour, staleness)
    withheld-span spike       -> SECURITY (likely injection-laden content indexed)
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import asdict, dataclass, field

import numpy as np

from codegraph.observe.events import TelemetryEvent

# metric -> (group, bad direction: +1 means "higher is worse")
METRICS: dict[str, tuple[str, int]] = {
    "hallucinated_symbol_rate": ("quality", +1),
    "invalid_citation_rate": ("quality", +1),
    "uncited_share": ("quality", +1),
    "verifier_fail_rate": ("quality", +1),
    "abstention_rate": ("quality", +1),
    "latency_p95_s": ("ops", +1),
    "cost_per_answer": ("ops", +1),
    "frontier_share": ("ops", 0),  # both directions are suspicious (router miscalibration either way)
    "cache_hit_rate": ("ops", 0),
    "index_age_h": ("ops", +1),
    "withheld_per_answer": ("security", +1),
}
Z_FLOOR = {  # minimum std, so a perfectly stable reference doesn't make tiny wobbles look like 10 sigma
    "hallucinated_symbol_rate": 0.005, "invalid_citation_rate": 0.005, "uncited_share": 0.02,
    "verifier_fail_rate": 0.02, "abstention_rate": 0.02, "latency_p95_s": 0.25, "cost_per_answer": 0.002,
    "frontier_share": 0.04, "cache_hit_rate": 0.04, "index_age_h": 6.0, "withheld_per_answer": 0.01,
}


def window_metrics(events: list[TelemetryEvent]) -> dict[str, float]:
    if not events:
        return {}
    llm = [e for e in events if e.route in ("llm", "extractive")]
    ids = sum(e.identifiers for e in llm)
    cites = sum(e.citations for e in llm)
    sents = sum(e.sentences for e in llm)
    lat = sorted(e.latency_s for e in events)
    tiered = [e for e in events if e.tier]
    return {
        "n": len(events),
        "hallucinated_symbol_rate": sum(e.unknown_identifiers for e in llm) / ids if ids else 0.0,
        "invalid_citation_rate": sum(e.invalid_citations for e in llm) / cites if cites else 0.0,
        "uncited_share": sum(e.uncited_sentences for e in llm) / sents if sents else 0.0,
        "verifier_fail_rate": sum(1 for e in llm if e.verified is False) / len(llm) if llm else 0.0,
        "abstention_rate": sum(e.abstained for e in llm) / len(llm) if llm else 0.0,
        "latency_p95_s": lat[min(len(lat) - 1, int(math.ceil(0.95 * len(lat))) - 1)],
        "cost_per_answer": sum(e.cost_usd for e in events) / len(events),
        "frontier_share": sum(e.tier == "frontier" for e in tiered) / len(tiered) if tiered else 0.0,
        "cache_hit_rate": sum(e.cache_hit for e in events) / len(events),
        "index_age_h": max(e.index_age_s for e in events) / 3600,
        "withheld_per_answer": sum(e.withheld_spans for e in events) / len(events),
    }


def kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = 0) -> np.ndarray:
    """k-means++ init + Lloyd iterations on L2-normalized rows (cosine geometry). Returns centroids."""
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = np.min(1 - x @ np.stack(centers).T, axis=1).clip(min=0)
        probs = d / d.sum() if d.sum() > 0 else None
        centers.append(x[rng.choice(len(x), p=probs)])
    c = np.stack(centers)
    for _ in range(iters):
        assign = np.argmax(x @ c.T, axis=1)
        new = np.stack([x[assign == j].mean(0) if np.any(assign == j) else c[j] for j in range(k)])
        new /= np.linalg.norm(new, axis=1, keepdims=True).clip(min=1e-9)
        if np.allclose(new, c):
            break
        c = new
    return c


def psi(ref: np.ndarray, cur: np.ndarray, eps: float = 1e-3) -> float:
    p = ref / ref.sum() + eps
    q = cur / cur.sum() + eps
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def mmd2(a: np.ndarray, b: np.ndarray, gamma: float = 1.0, max_n: int = 300, seed: int = 0) -> float:
    """Biased RBF-kernel MMD^2 between two samples (subsampled for speed)."""
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), min(len(a), max_n), replace=False)]
    b = b[rng.choice(len(b), min(len(b), max_n), replace=False)]

    def k(x, y):
        d = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
        return np.exp(-gamma * d.clip(min=0))

    return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


@dataclass
class Alert:
    window_start: float
    severity: str  # page | warn | info | security
    kind: str  # regression | shift_with_quality_impact | topic_shift | <metric>
    detail: str
    metrics: dict = field(default_factory=dict)


@dataclass
class WindowReport:
    start: float
    n: int
    psi: float | None
    mmd2: float | None
    metrics: dict
    z: dict
    breaches: list[str]


@dataclass
class DriftConfig:
    window_h: float = 6.0
    reference_days: float = 7.0
    k: int = 12
    psi_threshold: float = 0.25  # floor; the effective threshold is calibrated on reference windows
    psi_z: float = 3.0
    drift_windows: int = 4  # query drift uses a rolling union of this many windows (24 h): distribution tests need samples
    z_threshold: float = 4.0
    sustain: int = 2
    cooldown_h: float = 24.0
    min_events: int = 20


class DriftMonitor:
    def __init__(self, config: DriftConfig | None = None) -> None:
        self.cfg = config or DriftConfig()

    def analyze(self, events: list[TelemetryEvent], qvecs: np.ndarray | None = None) -> tuple[list[WindowReport], list[Alert]]:
        cfg = self.cfg
        if not events:
            return [], []
        order = np.argsort([e.ts for e in events])
        events = [events[i] for i in order]
        if qvecs is not None:
            qvecs = qvecs[order]
        t0 = events[0].ts
        w = cfg.window_h * 3600
        buckets: dict[int, list[int]] = {}
        for i, e in enumerate(events):
            buckets.setdefault(int((e.ts - t0) // w), []).append(i)
        ref_end = t0 + cfg.reference_days * 86400
        ref_idx = [i for i, e in enumerate(events) if e.ts < ref_end]
        ref_windows = [b for b, ix in buckets.items() if t0 + (b + 1) * w <= ref_end and len(ix) >= cfg.min_events]

        # reference distribution of window-level metrics
        ref_vals = {m: [] for m in METRICS}
        for b in ref_windows:
            wm = window_metrics([events[i] for i in buckets[b]])
            for m in METRICS:
                ref_vals[m].append(wm[m])
        ref_stats = {m: (float(np.mean(v)), max(float(np.std(v)), Z_FLOOR[m])) for m, v in ref_vals.items() if v}

        centroids = ref_hist = None
        self.psi_threshold = cfg.psi_threshold
        if qvecs is not None and len(ref_idx) >= cfg.k * 5:
            centroids = kmeans(qvecs[ref_idx], cfg.k)
            ref_hist = np.bincount(np.argmax(qvecs[ref_idx] @ centroids.T, axis=1), minlength=len(centroids)).astype(float)
            # PSI is biased upward on small windows (~(k-1)/n with no shift at all). Calibrate the threshold
            # on the PSI of the reference windows themselves instead of trusting a textbook constant.
            ref_psis = [
                psi(ref_hist, np.bincount(np.argmax(qvecs[self._rolling(buckets, b)] @ centroids.T, axis=1),
                                          minlength=len(centroids)).astype(float))
                for b in ref_windows if b >= cfg.drift_windows - 1
            ]
            if len(ref_psis) >= 4:
                self.psi_threshold = max(cfg.psi_threshold, float(np.mean(ref_psis) + cfg.psi_z * np.std(ref_psis)))

        reports: list[WindowReport] = []
        for b in sorted(buckets):
            ix = buckets[b]
            start = t0 + b * w
            if start + w <= ref_end or len(ix) < cfg.min_events:
                continue
            wm = window_metrics([events[i] for i in ix])
            z, breaches = {}, []
            for m, (group, direction) in METRICS.items():
                if m not in ref_stats:
                    continue
                mean, std = ref_stats[m]
                zz = (wm[m] - mean) / std
                z[m] = round(zz, 2)
                if (direction == 0 and abs(zz) >= cfg.z_threshold) or (direction != 0 and direction * zz >= cfg.z_threshold):
                    breaches.append(m)
            p = d = None
            if centroids is not None:
                sample = self._rolling(buckets, b)
                cur = np.bincount(np.argmax(qvecs[sample] @ centroids.T, axis=1), minlength=len(centroids)).astype(float)
                p = round(psi(ref_hist, cur), 4)
                d = round(mmd2(qvecs[ref_idx], qvecs[sample]), 5)
                if p >= self.psi_threshold:
                    breaches.append("query_drift")
            reports.append(WindowReport(start, len(ix), p, d, {k: round(v, 5) for k, v in wm.items()}, z, breaches))
        return reports, self._triage(reports)

    def _rolling(self, buckets: dict[int, list[int]], b: int) -> list[int]:
        out: list[int] = []
        for j in range(b - self.cfg.drift_windows + 1, b + 1):
            out.extend(buckets.get(j, []))
        return out

    def _triage(self, reports: list[WindowReport]) -> list[Alert]:
        cfg = self.cfg
        alerts: list[Alert] = []
        last_fired: dict[str, float] = {}
        streak: dict[str, int] = {}
        for r in reports:
            current = set(r.breaches)
            for key in list(streak):
                if key not in current:
                    del streak[key]
            for key in current:
                streak[key] = streak.get(key, 0) + 1
            sustained = {k for k, n in streak.items() if n >= cfg.sustain}
            if not sustained:
                continue
            quality = sorted(m for m in sustained if METRICS.get(m, ("", 0))[0] == "quality")
            ops = sorted(m for m in sustained if METRICS.get(m, ("", 0))[0] == "ops")
            security = sorted(m for m in sustained if METRICS.get(m, ("", 0))[0] == "security")
            drift = "query_drift" in sustained
            candidates: list[tuple[str, str, str]] = []
            if quality and drift:
                candidates.append(("page", "shift_with_quality_impact", f"query drift (PSI {r.psi}) and {', '.join(quality)}"))
            elif quality:
                candidates.append(("page", "regression", f"{', '.join(quality)} degraded with no query drift (PSI {r.psi})"))
            elif drift:
                candidates.append(("info", "topic_shift", f"query distribution shifted (PSI {r.psi}); quality stable"))
            for m in ops:
                candidates.append(("warn", m, f"{m}={r.metrics[m]} (z={r.z[m]})"))
            for m in security:
                candidates.append(("security", m, f"{m}={r.metrics[m]} (z={r.z[m]}): injection-like content is reaching retrieval"))
            for severity, kind, detail in candidates:
                if r.start - last_fired.get(kind, -1e18) < cfg.cooldown_h * 3600:
                    continue
                last_fired[kind] = r.start
                alerts.append(Alert(r.start, severity, kind, detail, {k: r.metrics.get(k) for k in quality + ops + security}))
        return alerts


def send_webhook(url: str, alert: Alert, timeout: float = 5.0) -> int:
    body = json.dumps({"source": "codegraph", **asdict(alert)}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - operator-configured endpoint
        return r.status
