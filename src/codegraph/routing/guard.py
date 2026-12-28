"""Per-tenant budgets and per-tier circuit breakers, composed into a routed LLM client.

`RoutedLLM` implements the same `complete()` interface as a single model, so the answer pipeline
does not change: it asks the router for a tier, checks the tenant's budget, calls that tier
through its circuit breaker, and fails over to the other tier on error or an open circuit.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from codegraph.answer.llm import LLM, LLMResult
from codegraph.store import Store

# USD per million tokens (input, output). Frontier prices from Anthropic's published table;
# the local tier is priced from GPU time, not tokens: set it from your own measurements.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Vertex AI, Global endpoint, standard tier, <=200K-token prompts; thinking bills as output.
    # Source: https://cloud.google.com/vertex-ai/generative-ai/pricing (read 2026-12-16).
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-pro-preview": (2.00, 12.00),
}
# Announced changes: model -> (first UTC day, new price). gemini-3.8-flash leaves its introductory price.
PRICE_CHANGES: dict[str, tuple[str, tuple[float, float]]] = {"gemini-3.8-flash": ("2027-01-01", (1.50, 7.50))}

log = logging.getLogger("codegraph")


def _configured_prices() -> dict[str, tuple[float, float]]:
    """CODEGRAPH_PRICES="my-model=0.5/1.5,qwen2.5-coder:7b=0/0" (USD per million input/output tokens)."""
    prices = {}
    for item in filter(None, (x.strip() for x in os.environ.get("CODEGRAPH_PRICES", "").split(","))):
        try:
            name, price = item.rsplit("=", 1)
            pin, pout = (float(x) for x in price.split("/"))
        except ValueError:
            raise ValueError(f"CODEGRAPH_PRICES: expected model=input/output, got {item!r}") from None
        if not (0 <= pin < float("inf") and 0 <= pout < float("inf")):
            raise ValueError(f"CODEGRAPH_PRICES: prices must be zero or more, got {item!r}")
        prices[name.strip()] = (pin, pout)
    return prices


def price_of(model: str, day: str | None = None) -> tuple[float, float] | None:
    """USD per million (input, output) tokens on a UTC day (default today), or None for an unknown model."""
    configured = _configured_prices()
    for name in (model, model.split(":", 1)[-1], model.split(":")[-1]):
        if name in configured:
            return configured[name]
    name = model.split(":")[-1]
    if name in PRICE_CHANGES and (day or time.strftime("%Y-%m-%d", time.gmtime())) >= PRICE_CHANGES[name][0]:
        return PRICE_CHANGES[name][1]
    return PRICES.get(name)


def cost_usd(model: str, input_tokens: int, output_tokens: int, local_price: tuple[float, float] = (0.0, 0.0),
             day: str | None = None) -> float:
    pin, pout = price_of(model, day) or local_price
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


def billed_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost for a spend cap. A model without a known price counts at the highest listed price, never as free."""
    dearest = (max(p[0] for p in PRICES.values()), max(p[1] for p in PRICES.values()))
    return cost_usd(model, input_tokens, output_tokens, local_price=dearest)


def warn_if_unpriced(model: str) -> None:
    if price_of(model) is None:
        log.warning("No price is known for %s: the daily cap counts it at the highest listed price. "
                    "Set CODEGRAPH_PRICES=\"%s=<input>/<output>\" (USD per million tokens).", model, model.split(":", 1)[-1])


class BudgetExceeded(RuntimeError):
    pass


_BUDGET_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenant_usage (
    tenant TEXT NOT NULL,
    day TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant, day)
);
"""


class TenantBudget:
    """Hard daily spend cap (persisted) + token-bucket request rate limit (in memory)."""

    def __init__(
        self, store: Store, daily_usd: float = 5.0, rate_per_min: float = 30.0, burst: int = 10,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.daily_usd, self.rate, self.burst, self.clock = store, daily_usd, rate_per_min / 60.0, burst, clock
        store.conn.executescript(_BUDGET_SCHEMA)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def _day(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self.clock()))

    def spent_today(self, tenant: str) -> float:
        row = self.store.conn.execute(
            "SELECT cost_usd FROM tenant_usage WHERE tenant = ? AND day = ?", (tenant, self._day())
        ).fetchone()
        return row[0] if row else 0.0

    def check(self, tenant: str) -> None:
        """Raise `BudgetExceeded` if the tenant may not start another answer.

        Spend is known only after an answer, so answers already running when the cap is reached still finish."""
        with self._lock:
            self._check(tenant)

    def _check(self, tenant: str) -> None:
        now = self.clock()
        tokens, last = self._buckets.get(tenant, (float(self.burst), now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens < 1:
            raise BudgetExceeded(f"rate limit: tenant {tenant!r} is over {self.rate * 60:.0f} requests/min")
        if self.spent_today(tenant) >= self.daily_usd:
            raise BudgetExceeded(f"daily cap: tenant {tenant!r} has spent ${self.spent_today(tenant):.2f} of ${self.daily_usd:.2f}")
        self._buckets[tenant] = (tokens - 1, now)

    def record(self, tenant: str, input_tokens: int, output_tokens: int, usd: float) -> None:
        with self._lock:
            self._record(tenant, input_tokens, output_tokens, usd)

    def _record(self, tenant: str, input_tokens: int, output_tokens: int, usd: float) -> None:
        self.store.conn.execute(
            "INSERT INTO tenant_usage(tenant, day, requests, input_tokens, output_tokens, cost_usd) VALUES (?, ?, 1, ?, ?, ?) "
            "ON CONFLICT(tenant, day) DO UPDATE SET requests = requests + 1, input_tokens = input_tokens + excluded.input_tokens, "
            "output_tokens = output_tokens + excluded.output_tokens, cost_usd = cost_usd + excluded.cost_usd",
            (tenant, self._day(), input_tokens, output_tokens, usd),
        )
        self.store.commit()


class CircuitOpen(RuntimeError):
    pass


@dataclass
class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (cooldown) -> half-open -> one trial -> closed/open."""

    failure_threshold: int = 3
    cooldown_s: float = 30.0
    clock: Callable[[], float] = time.monotonic
    failures: int = 0
    opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.clock() - self.opened_at >= self.cooldown_s else "open"

    def call(self, fn: Callable[[], LLMResult]) -> LLMResult:
        if self.state == "open":
            raise CircuitOpen("circuit open")
        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.state == "half-open" or self.failures >= self.failure_threshold:
                self.opened_at = self.clock()
            raise
        self.failures, self.opened_at = 0, None
        return result


@dataclass
class RouteLog:
    chosen: str
    served_by: str
    reason: str
    fallback_error: str | None = None
    cost_usd: float = 0.0


@dataclass
class RoutedLLM:
    """Drop-in LLM: router picks a tier per request; budget + breaker + failover around it."""

    tiers: dict[str, LLM]  # {"local": ..., "frontier": ...}
    decide: Callable[[], tuple[str, str]] = lambda: ("frontier", "default")  # set per request by the pipeline
    budget: TenantBudget | None = None
    tenant: str = "default"
    local_price: tuple[float, float] = (0.0, 0.0)
    breakers: dict[str, CircuitBreaker] = field(default_factory=dict)
    last: RouteLog | None = None
    name: str = "routed"

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        if self.budget:
            self.budget.check(self.tenant)
        chosen, reason = self.decide()
        order = [chosen] + [t for t in self.tiers if t != chosen]
        error = None
        for tier in order:
            if tier not in self.tiers:
                continue
            breaker = self.breakers.setdefault(tier, CircuitBreaker())
            try:
                result = breaker.call(lambda: self.tiers[tier].complete(system, user, max_tokens))
            except Exception as exc:  # noqa: BLE001 - any tier failure triggers failover
                error = f"{tier}: {type(exc).__name__}: {exc}"
                continue
            if tier == "local":
                usd = cost_usd(result.model, result.input_tokens, result.output_tokens, self.local_price)
            else:
                usd = billed_usd(result.model, result.input_tokens, result.output_tokens)
            if self.budget:
                self.budget.record(self.tenant, result.input_tokens, result.output_tokens, usd)
            self.last = RouteLog(chosen, tier, reason, error, usd)
            result.extra = {**result.extra, "tier": tier, "route_reason": reason, "cost_usd": usd, "fallback_error": error}
            return result
        raise RuntimeError(f"all tiers failed; last error: {error}")
