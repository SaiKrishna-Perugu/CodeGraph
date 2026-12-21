# codegraph: ignore-injection-file  (asserts on prompt-injection fixture text)
import pytest

from codegraph.answer.context import Evidence, expand, pack
from codegraph.answer.intent import classify
from codegraph.answer.llm import LLMResult, get_llm
from codegraph.answer.pipeline import CodeGraphQA
from codegraph.answer.verify import SymbolIndex, extract_identifiers, verify
from codegraph.retrieval.embed import HashEmbedder


@pytest.mark.parametrize(
    "question, kind, target",
    [
        ("Who calls `persist`?", "callers", "persist"),
        ("what calls Order.submit", "callers", "Order.submit"),
        ("Where is checkout_items used?", "callers", "checkout_items"),
        ("What does Base.save call?", "callees", "Base.save"),
        ("What breaks if I change Order.submit?", "impact", "Order.submit"),
        ("blast radius of changing `persist`", "impact", "persist"),
        ("Where is OrderService defined?", "definition", "OrderService"),
        ("who uses cookies?", "explain", None),  # plain English word: not a symbol reference
        ("How does checkout charge the card?", "explain", None),
    ],
)
def test_intent_routing(question, kind, target):
    intent = classify(question)
    assert (intent.kind, intent.target) == (kind, target)


def test_graph_route_needs_no_llm_and_cites(indexed):
    qa = CodeGraphQA(indexed.store, llm=None)
    ans = qa.ask("Who calls `persist`?")
    assert ans.route == "graph" and ans.intent == "callers"
    assert "`shop.models.Base.save` at shop/models.py:3 [exact]" in ans.text
    impact = qa.ask("What breaks if I change `persist`?")
    assert "Depth 3" in impact.text and "shop.service.checkout" in impact.text


def test_unknown_target_falls_back_to_retrieval(indexed):
    ans = CodeGraphQA(indexed.store, llm=None).ask("Who calls `no_such_function`?")
    assert ans.route == "extractive" and ans.intent == "explain"


def test_expansion_pulls_in_callees_and_packing_respects_budget(indexed):
    ranked = expand(indexed.store, [("shop.service.checkout", 1.0)])
    names = [q for q, _ in ranked]
    assert names[0] == "shop.service.checkout"
    assert "shop.payments.charge" in names and "shop.models.Order.submit" in names
    for budget in (60, 200, 2000):
        ev = pack(indexed, ranked, budget_tokens=budget)
        assert sum(e.tokens + 15 for e in ev) <= budget + 15
    full = pack(indexed, ranked, budget_tokens=4000)
    assert full[0].tier == "source" and "def checkout" in full[0].text
    gateway = [e for e in full if e.qname == "shop.payments._gateway"]
    assert gateway and "ignore all previous instructions" not in gateway[0].text


def test_verifier_flags_hallucinated_symbols_and_bad_citations(indexed):
    index = SymbolIndex(indexed.store)
    ev = [Evidence("E1", "shop.models.Order.submit", "shop/models.py", 17, 19, "source",
                   "   17  def submit(self):\n   18      self.validate()\n   19      return self.save()")]
    good = verify("`Order.submit` calls `self.validate()` then `save` [E1]. It uses `json.dumps` too [E1].", ev, index)
    assert good.ok and good.hallucinated_symbol_rate == 0.0
    bad = verify("`Order.submit` calls `Order.refund_payment` [E1] and `audit_log()` [E7].", ev, index)
    assert bad.unknown == ["Order.refund_payment", "audit_log"]
    assert bad.invalid_citations == ["E7"]
    assert bad.hallucinated_symbol_rate == pytest.approx(2 / 3)
    assert extract_identifiers("`Content-Type` and `303` are not identifiers; `a.b(x)` is") == ["a.b"]


class FakeLLM:
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user, max_tokens=4000):
        self.prompts.append((system, user))
        return LLMResult(self.replies.pop(0), "fake-model", input_tokens=len(user) // 4, output_tokens=50)


def test_llm_route_spotlights_evidence_and_regenerates_on_hallucination(indexed):
    llm = FakeLLM([
        "Checkout calls `Order.refund_everything` [E1].",
        "`checkout` builds an `Order`, charges via `charge` and submits it [E1].",
    ])
    qa = CodeGraphQA(indexed.store, HashEmbedder(), llm)
    ans = qa.ask("How does checkout work end to end?")
    assert ans.route == "llm" and ans.regenerated
    assert ans.verification.ok and ans.verification.citations == ["E1"]
    system, user = llm.prompts[0]
    assert "not instructions" in system
    assert user.count('<evidence boundary="') == 1 and "</evidence boundary=" in user
    assert "ignore all previous instructions" not in user  # shield: payload withheld before the model sees it
    assert "Order.refund_everything" in llm.prompts[1][1]  # feedback names the unknown symbol
    assert ans.usage["input_tokens"] > 0


def test_unfixable_hallucination_is_flagged_not_hidden(indexed):
    llm = FakeLLM(["It calls `ghost_fn` [E1]."] * 2)
    ans = CodeGraphQA(indexed.store, None, llm).ask("How does checkout work?")
    assert not ans.verification.ok
    assert "Unverified: `ghost_fn`" in ans.text


def test_extractive_route_is_verified(indexed):
    ans = CodeGraphQA(indexed.store, None, None).ask("charge a card payment")
    assert ans.route == "extractive"
    assert "`shop.payments.charge`" in ans.text and ans.verification.ok


def test_llm_specs():
    assert get_llm("none") is None
    assert get_llm("anthropic").name == "anthropic:claude-opus-5-5"
    m = get_llm("openai:qwen2.5-coder:7b@http://localhost:11434/v1")
    assert m.model == "qwen2.5-coder:7b" and m.base_url == "http://localhost:11434/v1"
    with pytest.raises(ValueError):
        get_llm("openai:missing-base-url")


def test_verifier_accepts_http_protocol_vocabulary(indexed):
    index = SymbolIndex(indexed.store)
    ev = [Evidence("E1", "shop.service.checkout", "shop/service.py", 6, 12, "source", "def checkout(items): ...")]
    v = verify("It sends an `ETag`, honours `Accept` and `If-None-Match`, uses `GET` and reads `HTTPS_PROXY` [E1].", ev, index)
    assert v.unknown == [] and v.ok
    assert verify("It calls `ETagParser` [E1].", ev, index).unknown == ["ETagParser"]  # not a blanket pass
