import numpy as np
import pytest

from codegraph.answer.context import Evidence
from codegraph.answer.llm import LLMResult
from codegraph.answer.pipeline import CodeGraphQA
from codegraph.indexer import index_repo
from codegraph.retrieval.embed import HashEmbedder
from codegraph.routing.cache import SemanticCache, normalize
from codegraph.routing.guard import (
    BudgetExceeded, CircuitBreaker, CircuitOpen, RoutedLLM, TenantBudget, cost_usd,
)
from codegraph.routing.router import (
    LogisticRouter, RouteFeatures, RuleRouter, choose_threshold, extract_features, label_example, pareto,
)
from codegraph.store import Store


class FakeLLM:
    def __init__(self, model="fake", reply="`checkout` calls `charge` [E1].", fail=False):
        self.name, self.model, self.reply, self.fail, self.calls = model, model, reply, fail, 0

    def complete(self, system, user, max_tokens=4000):
        self.calls += 1
        if self.fail:
            raise ConnectionError("tier down")
        return LLMResult(self.reply, self.model, input_tokens=1000, output_tokens=200)


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


# ---- semantic cache ---------------------------------------------------------------------------
def test_cache_hits_exact_and_paraphrase_and_invalidates_on_code_change(sample_repo, tmp_path):
    with Store(tmp_path / "g.db") as store:
        index_repo(sample_repo, store)
        cache = SemanticCache(store, HashEmbedder(), threshold=0.8)
        cache.put("How does checkout charge the card?", {"text": "via charge [E1]"}, ["shop.payments.charge"])
        assert normalize("How does  checkout charge the card?!") == normalize("how does checkout charge the card")
        hit = cache.lookup("how does checkout charge the card")
        assert hit and hit.exact and hit.answer["text"] == "via charge [E1]"
        para = cache.lookup("How does the checkout charge a card?")
        assert para and not para.exact and para.similarity >= 0.8
        assert cache.lookup("What is the order total?") is None

        # An unrelated file changes: still valid.
        (sample_repo / "shop/extra.py").write_text("def unrelated():\n    return 1\n")
        index_repo(sample_repo, store)
        assert cache.lookup("How does checkout charge the card?") is not None
        # The cited file changes: the entry is evicted, whatever the similarity.
        p = sample_repo / "shop/payments.py"
        p.write_text(p.read_text().replace("return _gateway(amount)", "return _gateway(amount * 100)"))
        index_repo(sample_repo, store)
        assert cache.lookup("How does checkout charge the card?") is None
        assert cache.stats.stale_evictions == 1 and cache.size() == 0


def test_pipeline_serves_second_ask_from_cache(indexed):
    llm = FakeLLM(reply="`checkout` builds an `Order` and calls `charge` [E1].")
    qa = CodeGraphQA(indexed.store, HashEmbedder(), llm, cache=SemanticCache(indexed.store, HashEmbedder()))
    first = qa.ask("How does checkout work end to end?")
    second = qa.ask("How does checkout work end to end?")
    assert first.route == "llm" and second.route == "cache" and llm.calls == 1
    assert second.text == first.text and second.routing["original_route"] == "llm"
    assert [e.id for e in second.evidence] == [e.id for e in first.evidence]


def test_unverified_answers_are_not_cached(indexed):
    llm = FakeLLM(reply="It calls `ghost_fn` [E1].")
    cache = SemanticCache(indexed.store, None)
    CodeGraphQA(indexed.store, None, llm, cache=cache).ask("How does checkout work?")
    assert cache.size() == 0


# ---- router -----------------------------------------------------------------------------------
def ev(n_files=1, tokens=400, mentions=0):
    out = [Evidence(f"E{i+1}", f"m{i}.f", f"m{i % n_files}.py", 1, 10, "source", "x" * tokens * 4) for i in range(n_files)]
    if mentions:
        out.append(Evidence(f"E{n_files+1}", "(related symbols)", "-", 0, 0, "mention", "; ".join(["a"] * mentions)))
    return out


def test_feature_extraction_and_rule_router():
    f = extract_features("Why is the redirect logic designed this way?", ev(2))
    assert f.reasoning_words == 2 and f.n_files == 2
    r = RuleRouter()
    assert r.decide(f).tier == "frontier"
    assert r.decide(extract_features("Where is the netrc file read?", ev(1))).tier == "local"
    # v2: evidence breadth alone no longer escalates (measured: graph expansion spans many files routinely)
    assert r.decide(extract_features("Where is the netrc file read?", ev(6))).tier == "local"
    assert RuleRouter(max_files=4).decide(extract_features("Where is the netrc file read?", ev(6))).tier == "frontier"


def test_logistic_router_learns_save_load(tmp_path):
    rng = np.random.default_rng(0)
    feats, labels = [], []
    for _ in range(300):
        files = int(rng.integers(1, 9))
        reasoning = int(rng.integers(0, 2))
        f = RouteFeatures(8, reasoning, files, min(files, 5), files, files * 600, 0)
        feats.append(f)
        labels.append(1.0 if files <= 3 and not reasoning else 0.0)
    X, y = np.stack([f.vector() for f in feats]), np.array(labels)
    router = LogisticRouter.fit(X, y)
    acc = np.mean([(router.p_local_ok(f) >= 0.5) == bool(lab) for f, lab in zip(feats, labels)])
    assert acc > 0.9
    router.save(tmp_path / "router.json")
    again = LogisticRouter.load(tmp_path / "router.json")
    assert again.p_local_ok(feats[0]) == pytest.approx(router.p_local_ok(feats[0]))


def test_pareto_threshold_meets_quality_at_lowest_cost():
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2])
    ok = np.array([1, 1, 1, 0, 0, 0], dtype=float)
    pts = pareto(p, ok, local_cost=0.1, frontier_cost=1.0)
    best = choose_threshold(pts, min_quality=1.0)
    assert best.threshold == pytest.approx(0.7) and best.local_share == pytest.approx(0.5)
    assert best.cost == pytest.approx((3 * 0.1 + 3 * 1.0) / 6)
    all_frontier = [x for x in pts if x.local_share == 0][0]
    assert all_frontier.cost == 1.0 and all_frontier.quality == 1.0


def test_label_example_uses_verifier_and_judge():
    answers = {"local": ("short answer", True), "frontier": ("long answer", True)}
    rec = label_example("q?", ev(1), lambda tier: answers[tier], judge=lambda q, cand, ref: 1.0 if cand == ref else 0.95)
    assert rec.local_ok and rec.local_score == 0.95
    answers["local"] = ("short answer", False)  # failed verification: never "ok", whatever the judge says
    assert not label_example("q?", ev(1), lambda tier: answers[tier], judge=lambda q, c, r: 1.0).local_ok


# ---- budgets, breaker, failover ----------------------------------------------------------------
def test_tenant_rate_limit_and_daily_cap(tmp_path):
    clock = Clock()
    with Store(tmp_path / "b.db") as store:
        b = TenantBudget(store, daily_usd=0.05, rate_per_min=60, burst=2, clock=clock)
        b.check("acme")
        b.check("acme")
        with pytest.raises(BudgetExceeded, match="rate limit"):
            b.check("acme")
        clock.t += 1.0  # refills one token per second at 60/min
        b.check("acme")
        b.record("acme", 1000, 2000, cost_usd("claude-opus-5-5", 1000, 2000))  # $0.044
        clock.t += 5
        b.check("acme")
        b.record("acme", 1000, 2000, 0.044)
        clock.t += 5
        with pytest.raises(BudgetExceeded, match="daily cap"):
            b.check("acme")
        b.check("other-tenant")  # caps are per tenant


def test_circuit_breaker_state_machine():
    clock = Clock(0.0)
    br = CircuitBreaker(failure_threshold=2, cooldown_s=10, clock=clock)

    def boom():
        raise TimeoutError()

    for _ in range(2):
        with pytest.raises(TimeoutError):
            br.call(boom)
    assert br.state == "open"
    with pytest.raises(CircuitOpen):
        br.call(lambda: LLMResult("x", "m"))
    clock.t = 11
    assert br.state == "half-open"
    with pytest.raises(TimeoutError):
        br.call(boom)  # failed trial re-opens immediately
    assert br.state == "open"
    clock.t = 22
    assert br.call(lambda: LLMResult("ok", "m")).text == "ok" and br.state == "closed"


def test_routed_llm_fails_over_and_prices(tmp_path):
    local = FakeLLM("qwen2.5-coder:7b", fail=True)
    frontier = FakeLLM("claude-opus-5-5")
    with Store(tmp_path / "r.db") as store:
        routed = RoutedLLM({"local": local, "frontier": frontier}, budget=TenantBudget(store), tenant="acme")
        routed.decide = lambda: ("local", "test")
        res = routed.complete("s", "u")
        assert res.extra["tier"] == "frontier" and "local: ConnectionError" in res.extra["fallback_error"]
        assert res.extra["cost_usd"] == pytest.approx((1000 * 4 + 200 * 20) / 1e6)
        for _ in range(3):
            routed.complete("s", "u")
        assert routed.breakers["local"].state == "open"
        calls_before = local.calls
        routed.complete("s", "u")
        assert local.calls == calls_before  # open circuit: the dead tier is skipped without a call


def test_pipeline_routes_by_evidence(indexed):
    local, frontier = FakeLLM("qwen2.5-coder:7b"), FakeLLM("claude-opus-5-5")
    routed = RoutedLLM({"local": local, "frontier": frontier})
    qa = CodeGraphQA(indexed.store, None, routed, router=RuleRouter())
    a = qa.ask("Where does checkout charge the card?")
    assert a.routing["tier"] == "local" and a.routing["cost_usd"] == 0.0
    b = qa.ask("Why is checkout designed to submit the order after charging?")
    assert b.routing["tier"] == "frontier" and b.routing["route_reason"] == "reasoning-style question"


def test_label_generation_and_training_end_to_end(indexed, tmp_path):
    import json

    from codegraph.routing.labeling import generate_labels, make_judge, train

    class Judge:
        name = "judge"

        def complete(self, system, user, max_tokens=4000):
            return LLMResult("8", "judge")

    local = FakeLLM("qwen", reply="`checkout` calls `charge` [E1].")
    frontier = FakeLLM("claude-opus-5-5", reply="`checkout` builds an `Order` then calls `charge` [E1].")
    qa = CodeGraphQA(indexed.store, None, None)
    out = tmp_path / "labels.jsonl"
    qs = [f"How does checkout handle case {i}?" for i in range(12)] + [f"Why is order design {i} like this?" for i in range(12)]
    assert generate_labels(qa, qs, local, frontier, Judge(), out) == 24
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows[0]["local_score"] == 0.8 and rows[0]["frontier_score"] == 1.0 and not rows[0]["local_ok"]
    assert make_judge(Judge())("q", "same", "same") == 1.0
    report = train(out, tmp_path / "router.json", local_cost=0.05, frontier_cost=1.0)
    assert report["examples"] == 24 and report["chosen"]["quality"] >= 0.95
    assert LogisticRouter.load(tmp_path / "router.json").threshold == report["chosen"]["threshold"]


def test_cross_validated_threshold_uses_every_example(tmp_path):
    import json

    from codegraph.routing.labeling import train

    rows = []
    for i in range(40):
        hard = i % 3 == 0
        f = RouteFeatures(30 if hard else 8, 0, 4, 4, 4, 2400, 0)
        rows.append({"features": f.__dict__, "local_ok": not hard})
    path = tmp_path / "labels.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    rep = train(path, tmp_path / "r.json", local_cost=0.1, frontier_cost=1.0, cv=5)
    assert rep["held_out"] == 40 and rep["evaluation"].startswith("5-fold")
    assert rep["chosen"]["quality"] >= 0.95 and rep["chosen"]["cost"] < 1.0  # separable: routes the easy ones cheap
