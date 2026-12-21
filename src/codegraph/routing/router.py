"""Tier routing: which model synthesizes an answer.

Tier 0 (no model) is already handled by the intent router for structural questions. For the rest,
the choice is between a self-hosted open-weight model ("local") and a frontier API ("frontier").

Features come from the *evidence pack*, which no generic LLM router has: how many symbols and
files the answer spans, how much source it must read, how confident the call edges between them
are. `RuleRouter` is the baseline; `LogisticRouter` is trained on labels produced by the pipeline
itself (`label_example`): the local answer is "sufficient" when it passes the deterministic verifier
and a judge scores it within `delta` of the frontier answer. The decision threshold is picked on
the cost/quality Pareto curve (`choose_threshold`), not fixed at 0.5.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from codegraph.answer.context import Evidence

_REASONING = re.compile(
    r"\b(why|design\w*|architect\w*|trade-?offs?|compare|difference|differ|interact|end[- ]to[- ]end|"
    r"overall|flow|lifecycle|refactor|should|best way|pros|cons)\b",
    re.I,
)


@dataclass(frozen=True)
class RouteFeatures:
    question_tokens: float
    reasoning_words: float
    n_evidence: float
    n_source: float
    n_files: float
    evidence_tokens: float
    mention_items: float

    def vector(self) -> np.ndarray:
        return np.array(
            [
                math.log1p(self.question_tokens),
                self.reasoning_words,
                math.log1p(self.n_evidence),
                self.n_source,
                math.log1p(self.n_files),
                math.log1p(self.evidence_tokens),
                math.log1p(self.mention_items),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def names() -> list[str]:
        return ["log_q_tokens", "reasoning_words", "log_n_evidence", "n_source", "log_n_files", "log_ev_tokens", "log_mentions"]


def extract_features(question: str, evidence: list[Evidence]) -> RouteFeatures:
    files = {e.path for e in evidence if e.tier != "mention"}
    mention = next((e for e in evidence if e.tier == "mention"), None)
    return RouteFeatures(
        question_tokens=len(question.split()),
        reasoning_words=len(_REASONING.findall(question)),
        n_evidence=len([e for e in evidence if e.tier != "mention"]),
        n_source=len([e for e in evidence if e.tier == "source"]),
        n_files=len(files),
        evidence_tokens=sum(e.tokens for e in evidence),
        mention_items=mention.text.count(";") + 1 if mention else 0,
    )


@dataclass
class RouteDecision:
    tier: str  # local | frontier
    p_local_ok: float | None
    reason: str


class RuleRouter:
    """Baseline: frontier only for reasoning-style questions, otherwise local.

    v1 also escalated when evidence spanned more than 4 files or 5,000 tokens. Measured on 35 labelled
    httpx questions (Gemini Flash-Lite vs Pro), that sent 97% of questions to the expensive tier while the
    cheap tier was judged sufficient on 97% of them: graph expansion routinely gathers evidence from many
    files, so evidence breadth says little about difficulty. Those triggers are now off by default;
    pass `max_files` / `max_tokens` to restore them.
    """

    def __init__(self, max_files: int | None = None, max_tokens: int | None = None) -> None:
        self.max_files, self.max_tokens = max_files, max_tokens

    def decide(self, f: RouteFeatures) -> RouteDecision:
        if f.reasoning_words:
            return RouteDecision("frontier", None, "reasoning-style question")
        if self.max_files is not None and f.n_files > self.max_files:
            return RouteDecision("frontier", None, f"evidence spans {int(f.n_files)} files")
        if self.max_tokens is not None and f.evidence_tokens > self.max_tokens:
            return RouteDecision("frontier", None, f"{int(f.evidence_tokens)} evidence tokens")
        return RouteDecision("local", None, "lookup-style question")


class LogisticRouter:
    """L2-regularized logistic regression on standardized features (numpy only; inspectable weights)."""

    def __init__(self, weights: np.ndarray, bias: float, mean: np.ndarray, std: np.ndarray, threshold: float) -> None:
        self.w, self.b, self.mean, self.std, self.threshold = weights, bias, mean, std, threshold

    def p_local_ok(self, f: RouteFeatures) -> float:
        z = float(((f.vector() - self.mean) / self.std) @ self.w + self.b)
        return 1 / (1 + math.exp(-z))

    def decide(self, f: RouteFeatures) -> RouteDecision:
        p = self.p_local_ok(f)
        tier = "local" if p >= self.threshold else "frontier"
        return RouteDecision(tier, p, f"p(local sufficient)={p:.2f} vs threshold {self.threshold:.2f}")

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, l2: float = 1.0, lr: float = 0.1, epochs: int = 3000) -> "LogisticRouter":
        mean, std = X.mean(0), X.std(0)
        std[std == 0] = 1
        Z = (X - mean) / std
        w, b = np.zeros(Z.shape[1]), 0.0
        n = len(y)
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            g = p - y
            w -= lr * (Z.T @ g / n + l2 * w / n)
            b -= lr * g.mean()
        return cls(w, b, mean, std, 0.5)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "features": RouteFeatures.names(), "weights": self.w.tolist(), "bias": self.b,
            "mean": self.mean.tolist(), "std": self.std.tolist(), "threshold": self.threshold,
        }, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "LogisticRouter":
        d = json.loads(Path(path).read_text())
        if d["features"] != RouteFeatures.names():
            raise ValueError("router was trained on a different feature set; retrain it")
        return cls(np.array(d["weights"]), d["bias"], np.array(d["mean"]), np.array(d["std"]), d["threshold"])


@dataclass
class ParetoPoint:
    threshold: float
    local_share: float
    cost: float  # relative to all-frontier = 1.0
    quality: float  # share of questions answered acceptably


def pareto(p_local_ok: np.ndarray, local_ok: np.ndarray, local_cost: float, frontier_cost: float) -> list[ParetoPoint]:
    """Sweep thresholds. Routing to frontier is assumed acceptable (quality reference = 1.0)."""
    points = []
    for t in sorted({0.0, 1.01, *np.round(p_local_ok, 4).tolist()}):
        to_local = p_local_ok >= t
        quality = float(np.mean(np.where(to_local, local_ok, 1.0)))
        cost = float(np.mean(np.where(to_local, local_cost, frontier_cost)) / frontier_cost)
        points.append(ParetoPoint(float(t), float(to_local.mean()), cost, quality))
    return points


def choose_threshold(points: list[ParetoPoint], min_quality: float = 0.95) -> ParetoPoint:
    """Cheapest operating point that keeps quality >= min_quality."""
    ok = [p for p in points if p.quality >= min_quality]
    return min(ok, key=lambda p: (p.cost, -p.quality)) if ok else max(points, key=lambda p: p.quality)


@dataclass
class LabelRecord:
    question: str
    features: dict
    local_verified: bool
    local_score: float
    frontier_score: float
    local_ok: bool


def label_example(
    question: str,
    evidence: list[Evidence],
    answer_with: Callable[[str], tuple[str, bool]],  # tier -> (answer text, verifier ok)
    judge: Callable[[str, str, str], float],  # (question, candidate, reference) -> score in [0, 1]
    delta: float = 0.1,
) -> LabelRecord:
    """Run both tiers on one question and label whether the local tier was good enough."""
    local_text, local_verified = answer_with("local")
    frontier_text, _ = answer_with("frontier")
    local_score = judge(question, local_text, frontier_text)
    frontier_score = judge(question, frontier_text, frontier_text)
    ok = local_verified and local_score >= frontier_score - delta
    return LabelRecord(question, asdict(extract_features(question, evidence)), local_verified, local_score, frontier_score, ok)
