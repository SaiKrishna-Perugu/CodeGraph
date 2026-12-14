"""One telemetry event per answered question.

Most LLM apps can only measure quality with human labels or a judge. CodeGraph's verifier gives
deterministic, per-answer quality signals for free: how many named identifiers could not be found,
how many citations point at evidence that was never provided, how many sentences carry no citation.
Those, plus routing, cost and latency, are what the drift monitor watches.

Questions are redacted (secrets + common PII) before they are stored or embedded.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass

from codegraph.security import redact

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_ABSTAIN = re.compile(
    r"\b(evidence (?:does not|doesn't) (?:contain|include|show)|not (?:in|covered by) the evidence|"
    r"insufficient evidence|cannot (?:determine|tell) from the evidence)\b",
    re.I,
)


def redact_query(text: str) -> str:
    text = redact(text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _IPV4.sub("[IP]", text)
    return _PHONE.sub("[PHONE]", text)


@dataclass
class TelemetryEvent:
    ts: float
    question: str  # redacted
    route: str  # graph | llm | extractive | cache
    intent: str
    model: str | None = None
    tier: str | None = None  # local | frontier | None
    verified: bool | None = None
    identifiers: int = 0
    unknown_identifiers: int = 0
    citations: int = 0
    invalid_citations: int = 0
    sentences: int = 0
    uncited_sentences: int = 0
    abstained: bool = False
    regenerated: bool = False
    evidence_tokens: int = 0
    withheld_spans: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    index_age_s: float = 0.0
    cache_hit: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def event_from_answer(answer, index_age_s: float = 0.0, ts: float | None = None) -> TelemetryEvent:
    v = answer.verification
    usage = answer.usage or {}
    routing = answer.routing or {}
    return TelemetryEvent(
        ts=ts if ts is not None else time.time(),
        question=redact_query(answer.question),
        route=answer.route,
        intent=answer.intent,
        model=answer.model,
        tier=routing.get("tier"),
        verified=v.ok if v is not None else None,
        identifiers=len(v.identifiers) if v else 0,
        unknown_identifiers=len(v.unknown) if v else 0,
        citations=len(v.citations) if v else 0,
        invalid_citations=len(v.invalid_citations) if v else 0,
        sentences=v.sentences if v else 0,
        uncited_sentences=v.uncited_sentences if v else 0,
        abstained=bool(_ABSTAIN.search(answer.text)),
        regenerated=answer.regenerated,
        evidence_tokens=int(answer.timings.get("evidence_tokens", 0)),
        withheld_spans=sum(e.text.count("[withheld: possible prompt injection") for e in answer.evidence),
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        cost_usd=float(routing.get("cost_usd") or 0.0),
        latency_s=float(answer.timings.get("total_s", 0.0)),
        index_age_s=index_age_s,
        cache_hit=answer.route == "cache",
    )
