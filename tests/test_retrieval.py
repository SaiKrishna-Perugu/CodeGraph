# codegraph: ignore-injection-file  (asserts on prompt-injection fixture text)
from codegraph.indexer import index_repo
from codegraph.retrieval.bm25 import BM25
from codegraph.retrieval.embed import HashEmbedder, ensure_embeddings
from codegraph.retrieval.search import ChunkRetriever, SymbolRetriever, _windows
from codegraph.retrieval.text import tokenize
from codegraph.store import Store

from conftest import FAKE_KEY


def test_identifier_tokenization():
    toks = tokenize("def _send_handling_redirects(self): HTTPTransport.handle_request")
    for t in ("send", "handling", "redirect", "send_handling_redirects", "http", "transport", "httptransport"):
        assert t in toks
    assert "self" not in toks and "def" not in toks
    assert tokenize("redirects") == tokenize("redirect")  # plural folding on both sides


def test_bm25_prefers_rarer_matching_terms():
    bm = BM25([["redirect", "url"], ["url", "url", "parse"], ["cookie", "jar"]])
    assert bm.search(["redirect", "url"], 3)[0][0] == 0


def test_cards_are_shielded(indexed):
    rows = indexed.conn.execute("SELECT qname, head, doc, body FROM cards").fetchall()
    cards = {r["qname"]: "\n".join((r["head"], r["doc"], r["body"])) for r in rows}
    assert "Charge a card." in cards["shop.payments.charge"]
    assert "calls: _gateway" in cards["shop.payments.charge"]
    assert "members: __init__, total, submit" in cards["shop.models.Order"]
    gateway = cards["shop.payments._gateway"]
    assert "ignore all previous instructions" not in gateway
    assert "[withheld: possible prompt injection at shop/payments.py:" in gateway
    assert all(FAKE_KEY not in c for c in cards.values())


def test_symbol_retrieval_bm25_and_hybrid(indexed):
    r = SymbolRetriever(indexed.store, None)
    assert r.search("charge a card payment", k=3, mode="bm25")[0].key == "shop.payments.charge"
    rh = SymbolRetriever(indexed.store, HashEmbedder())
    top = rh.search("persist an object", k=3, mode="hybrid")
    assert top[0].key == "shop.models.persist"
    assert top[0].bm25_rank == 1 and top[0].dense_rank is not None


def test_embeddings_are_content_addressed_and_incremental(sample_repo, tmp_path):
    with Store(tmp_path / "g.db") as store:
        index_repo(sample_repo, store)
        emb = HashEmbedder()
        items = lambda: [(r["sha"], r["head"] + r["doc"] + r["body"]) for r in store.conn.execute("SELECT * FROM cards")]  # noqa: E731
        first = ensure_embeddings(store, emb, items())
        assert first == store.conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0]
        assert ensure_embeddings(store, emb, items()) == 0
        p = sample_repo / "shop/payments.py"
        p.write_text(p.read_text().replace('"""Charge a card."""', '"""Charge a credit card."""'))
        index_repo(sample_repo, store)
        assert ensure_embeddings(store, emb, items()) == 1  # only charge()'s card text changed


def test_chunk_windows_cover_every_line():
    lines = [f"line {i} " + "x" * 50 for i in range(300)]
    wins = list(_windows(lines, max_chars=1000, overlap=3))
    covered = set()
    for s, e in wins:
        covered |= set(range(s, e + 1))
    assert covered == set(range(1, 301))
    assert all(sum(len(lines[i - 1]) + 1 for i in range(s, e + 1)) <= 1000 for s, e in wins)


def test_chunk_baseline_is_shielded_too(indexed):
    chunks = ChunkRetriever(indexed.store, None).docs
    text = "\n".join(c.text for c in chunks)
    assert "ignore all previous instructions" not in text and FAKE_KEY not in text


def test_tests_are_down_weighted_unless_asked_for(tmp_path):
    from conftest import SAMPLE_REPO, write_repo
    from codegraph.retrieval.search import is_test_path

    assert is_test_path("tests/client/test_auth.py") and is_test_path("pkg/test_x.py") and is_test_path("conftest.py")
    assert not is_test_path("httpx/_client.py") and not is_test_path("pkg/latest.py")
    repo = write_repo(tmp_path / "r", {**SAMPLE_REPO, "tests/test_charge.py": '''
        def test_charge_a_card_payment_twice():
            """charge a card payment twice and check the card payment result"""
    '''})
    with Store(tmp_path / "g.db") as store:
        index_repo(repo, store)
        r = SymbolRetriever(store, None)
        assert r.search("charge a card payment", k=1, mode="bm25")[0].key == "shop.payments.charge"
        assert r.search("tests for charge a card payment", k=1, mode="bm25")[0].key.startswith("tests.")
