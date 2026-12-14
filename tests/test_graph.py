def edge_map(q, qname):
    return {(e.dst, e.confidence) for e in q.callees(qname)}


def test_resolution_strategies(indexed):
    q = indexed
    checkout = edge_map(q, "shop.service.checkout")
    # `from shop import Order` is chased through shop/__init__.py's re-export, then to __init__ (constructor)
    assert ("shop.models.Order.__init__", "import") in checkout
    # aliased relative import
    assert ("shop.payments.charge", "import") in checkout
    # receiver is a local variable typed by `order = Order(items)`
    assert ("shop.models.Order.total", "inferred") in checkout
    assert ("shop.models.Order.submit", "inferred") in checkout

    submit = edge_map(q, "shop.models.Order.submit")
    assert submit == {("shop.models.Base.validate", "inherited"), ("shop.models.Base.save", "inherited")}

    assert edge_map(q, "shop.models.Base.save") == {("shop.models.persist", "exact")}
    # nested function sees enclosing scopes, then module scope
    assert edge_map(q, "shop.service.helper.inner") == {("shop.service.checkout", "exact")}
    assert edge_map(q, "shop.service.helper") == {("shop.service.helper.inner", "exact")}


def test_external_and_builtin_calls_never_become_edges(indexed):
    rows = indexed.conn.execute("SELECT expr, dst, confidence FROM calls WHERE expr IN ('json.dumps', 'sum')").fetchall()
    assert {(r["expr"], r["dst"], r["confidence"]) for r in rows} == {
        ("json.dumps", None, "external"),
        ("sum", None, "builtin"),
    }


def test_min_confidence_filters_weaker_edges(indexed):
    strict = {e.dst for e in indexed.callees("shop.service.checkout", min_confidence="import")}
    assert "shop.models.Order.total" not in strict
    assert "shop.payments.charge" in strict


def test_callers_carry_call_site_citations(indexed):
    (edge,) = indexed.callers("shop.models.persist")
    assert edge.src == "shop.models.Base.save"
    assert edge.citation == "shop/models.py:3"


def test_impact_is_transitive_and_ordered_by_depth(indexed):
    hits = [(h.qname, h.depth) for h in indexed.impact("shop.models.persist", max_depth=5)]
    assert hits == [
        ("shop.models.Base.save", 1),
        ("shop.models.Order.submit", 2),
        ("shop.service.checkout", 3),
        ("shop.service.helper.inner", 4),
        ("shop.service.helper", 5),
    ]
    assert [h.qname for h in indexed.impact("shop.models.persist", max_depth=2)] == [
        "shop.models.Base.save",
        "shop.models.Order.submit",
    ]


def test_lookup_by_suffix_and_short_name(indexed):
    assert [h.qname for h in indexed.lookup("Order.submit")] == ["shop.models.Order.submit"]
    assert [h.qname for h in indexed.lookup("persist")] == ["shop.models.persist"]
    assert indexed.lookup("does_not_exist") == []


def test_stats(indexed):
    s = indexed.stats()
    assert s["files"] == 4
    assert 0 < s["internal_resolution_rate"] <= 1
    assert s["findings"] == {"injection": 1, "secret": 1}


API_PY = '''
from .models import *


def append(x):
    return x


def run(items, gateway: "Order" = None):
    o = Order(items)
    o.submit()
    gateway.total()
    ", ".join(items)
    items.append(1)
    persist(o)
    with Order(items) as ctx:
        ctx.validate()
'''


def test_star_imports_typed_receivers_and_precision_guards(tmp_path):
    from codegraph.indexer import index_repo
    from codegraph.store import Store

    from conftest import SAMPLE_REPO, write_repo

    repo = write_repo(tmp_path / "r", {**SAMPLE_REPO, "shop/api.py": API_PY})
    with Store(tmp_path / "g.db") as store:
        index_repo(repo, store)
        rows = store.conn.execute("SELECT expr, dst, confidence FROM calls WHERE src = 'shop.api.run'").fetchall()
        got = {r["expr"]: (r["dst"], r["confidence"]) for r in rows}
    assert got["Order"] == ("shop.models.Order.__init__", "import")  # via star import
    assert got["persist"] == ("shop.models.persist", "import")  # via star import
    assert got["o.submit"] == ("shop.models.Order.submit", "inferred")  # o = Order(...)
    assert got["gateway.total"] == ("shop.models.Order.total", "inferred")  # string annotation
    assert got["ctx.validate"] == ("shop.models.Base.validate", "inferred")  # with ... as ctx, inherited member
    assert got["!.join"] == (None, "builtin")  # method on a literal
    # `items` is untyped and `append` is a list method: never guessed, even though shop.api.append exists
    assert got["items.append"] == (None, "ambiguous")
