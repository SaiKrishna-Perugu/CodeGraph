"""The invariant that makes incremental indexing trustworthy: incremental == full rebuild."""

from __future__ import annotations

import textwrap
from pathlib import Path

from codegraph.indexer import index_repo
from codegraph.store import Store


def snapshot(store: Store) -> dict:
    q = lambda sql: sorted(tuple(r) for r in store.conn.execute(sql))  # noqa: E731
    return {
        "symbols": q("SELECT qname, kind, path, start_line, end_line, signature, docstring, parent FROM symbols"),
        "calls": q("SELECT path, src, expr, line, dst, confidence FROM calls"),
        "imports": q("SELECT path, binding, target FROM imports"),
        "findings": q("SELECT path, line, category, rule, detail FROM findings"),
    }


def mutate(repo: Path) -> None:
    models = repo / "shop/models.py"
    # Order now overrides validate(): self.validate() in Order.submit must flip from inherited -> exact.
    models.write_text(
        models.read_text().replace(
            "    def submit(self):",
            "    def validate(self):\n        return bool(self.items)\n\n    def submit(self):",
        )
    )
    (repo / "shop/payments.py").unlink()  # edges into payments must disappear
    # A second `total` elsewhere: the typed edge for `order.total()` must not become ambiguous.
    (repo / "shop/extra.py").write_text(textwrap.dedent("""
        def total(xs):
            return len(xs)
    """))


def test_unchanged_reindex_is_a_noop(sample_repo, tmp_path):
    with Store(tmp_path / "g.db") as store:
        index_repo(sample_repo, store)
        before = snapshot(store)
        r = index_repo(sample_repo, store)
        assert r.touched == 0 and r.calls_resolved == 0
        assert snapshot(store) == before


def test_incremental_matches_full_rebuild(sample_repo, tmp_path):
    with Store(tmp_path / "inc.db") as inc:
        index_repo(sample_repo, inc)
        mutate(sample_repo)
        r = index_repo(sample_repo, inc)
        assert sorted(r.changed) == ["shop/models.py"]
        assert r.deleted == ["shop/payments.py"] and r.added == ["shop/extra.py"]
        incremental = snapshot(inc)

    with Store(tmp_path / "full.db") as full:
        index_repo(sample_repo, full)
        assert snapshot(full) == incremental

    calls = {(c[1], c[2]): (c[4], c[5]) for c in incremental["calls"]}
    assert calls[("shop.models.Order.submit", "self.validate")] == ("shop.models.Order.validate", "exact")
    assert calls[("shop.service.checkout", "do_charge")] == (None, "unresolved")
    assert calls[("shop.service.checkout", "order.total")] == ("shop.models.Order.total", "inferred")


def test_leaf_edit_re_resolves_only_affected_call_sites(sample_repo, tmp_path):
    with Store(tmp_path / "g.db") as store:
        index_repo(sample_repo, store)
        payments = sample_repo / "shop/payments.py"
        payments.write_text(payments.read_text().replace("return amount", "return round(amount, 2)"))
        r = index_repo(sample_repo, store)
        assert r.changed == ["shop/payments.py"]
        total = store.conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
        # payments.py + its importer (service.py) are re-resolved; models.py's call sites are untouched.
        untouched = store.conn.execute("SELECT COUNT(*) FROM calls WHERE path = 'shop/models.py'").fetchone()[0]
        assert 0 < r.calls_resolved <= total - untouched


def test_full_flag_rebuilds(sample_repo, tmp_path):
    with Store(tmp_path / "g.db") as store:
        index_repo(sample_repo, store)
        before = snapshot(store)
        r = index_repo(sample_repo, store, full=True)
        assert len(r.added) == 4
        assert snapshot(store) == before
