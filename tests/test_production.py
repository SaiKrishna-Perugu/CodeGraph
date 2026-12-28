# codegraph: ignore-injection-file  (asserts on prompt-injection fixture text)
"""Regression tests for the production-readiness audit: each one failed before its fix."""

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codegraph import server
from codegraph.answer.llm import GeminiLLM, LLMRefusal, LLMResult, describe_failure
from codegraph.indexer import index_repo
from codegraph.routing.guard import TenantBudget, billed_usd, price_of
from codegraph.shield.output import MAX_LINKS, filter_draft, filter_output
from codegraph.store import SCHEMA_VERSION, IndexOutdated, Store

from conftest import write_repo

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample-shop"
ASK = {"question": "How does checkout charge the customer?"}


class FakeModel:
    name = "openai-compat:mystery"

    def __init__(self, error=None, wait=None, tokens=(1000, 1000)):
        self.error, self.wait, self.tokens, self.started = error, wait, tokens, threading.Event()

    def complete(self, system, user, max_tokens=4000):
        self.started.set()
        if self.wait:
            assert self.wait.wait(20)
        if self.error:
            raise self.error
        return LLMResult("It charges the card [E1].", "mystery", *self.tokens)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "api.db"
    with Store(path) as s:
        index_repo(SAMPLE, s)
    return path


def make(db, monkeypatch, model=None, **kw):
    monkeypatch.setattr(server, "get_llm", lambda spec: model)
    return TestClient(server.create_app(db, llm_spec="fake" if model else None, api_keys=kw.pop("api_keys", ""), **kw))


# ---- access ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw", ["acme-secret1", "acme=secret1", "acme:", ":secret1", "acme:k1,", "acme:k1,b:k1"])
def test_malformed_keys_stop_the_server_and_are_not_printed(db, raw):
    with pytest.raises(ValueError, match="CODEGRAPH_API_KEYS") as e:
        server.create_app(db, api_keys=raw)
    assert "secret1" not in str(e.value) and "k1" not in str(e.value)


def test_no_keys_is_only_allowed_on_localhost(db, monkeypatch):
    monkeypatch.delenv("CODEGRAPH_API_KEYS", raising=False)
    monkeypatch.delenv("CODEGRAPH_ALLOW_NO_AUTH", raising=False)
    import uvicorn

    ran = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: ran.append(kw["host"]))
    with pytest.raises(ValueError, match="without API keys"):
        server.serve(db, host="0.0.0.0")
    server.serve(db, host="127.0.0.1")
    monkeypatch.setenv("CODEGRAPH_API_KEYS", "acme:k1")
    server.serve(db, host="0.0.0.0")
    monkeypatch.delenv("CODEGRAPH_API_KEYS")
    monkeypatch.setenv("CODEGRAPH_ALLOW_NO_AUTH", "1")
    server.serve(db, host="0.0.0.0")
    assert ran == ["127.0.0.1", "0.0.0.0", "0.0.0.0"]


# ---- answers do not block, and fail with a useful message ------------------------------------------------
def test_lookups_and_other_answers_continue_while_a_model_is_slow(db, monkeypatch):
    release = threading.Event()
    model = FakeModel(wait=release)
    with make(db, monkeypatch, model) as c:
        got = []
        t = threading.Thread(target=lambda: got.append(c.post("/v1/ask", json=ASK).status_code))
        t.start()
        try:
            assert model.started.wait(10)
            t0 = time.monotonic()
            assert c.get("/v1/symbols/Inventory.reserve/callers").status_code == 200
            assert c.get("/health").status_code == 200
            assert c.post("/v1/ask", json={"question": "Who calls Inventory.reserve?"}).json()["route"] == "graph"
            assert time.monotonic() - t0 < 5 and not got
        finally:
            release.set()
            t.join(20)
        assert got == [200]


def test_a_full_queue_answers_503(db, monkeypatch):
    release = threading.Event()
    pool = server._AnswerPool(lambda: None, workers=1, queue=1)
    try:
        assert pool.submit(lambda run: release.wait(20)) and pool.submit(lambda run: None)
        assert pool.submit(lambda run: None) is None
    finally:
        release.set()
        pool._executor.shutdown()


class Provider(Exception):
    def __init__(self, code):
        super().__init__("project my-secret-project")
        self.code = code


@pytest.mark.parametrize("error,status", [
    (Provider(500), 502), (Provider(429), 503), (Provider(403), 502), (TimeoutError(), 504), (LLMRefusal("x"), 422),
])
def test_model_failures_have_a_status_and_hide_provider_details(db, monkeypatch, error, status):
    r = make(db, monkeypatch, FakeModel(error)).post("/v1/ask", json=ASK)
    assert r.status_code == status and "model" in r.json()["detail"].lower() and "my-secret-project" not in r.text
    assert describe_failure(error)[0] == status


# ---- spend -------------------------------------------------------------------------------------------
def test_unpriced_models_count_against_the_cap(db, monkeypatch):
    monkeypatch.delenv("CODEGRAPH_PRICES", raising=False)
    c = make(db, monkeypatch, FakeModel(tokens=(1_000_000, 1_000_000)), daily_usd=0.01)
    assert [c.post("/v1/ask", json=ASK).status_code for _ in range(2)] == [200, 429]
    assert billed_usd("mystery", 1_000_000, 0) == 4.0


def test_prices_can_be_configured(monkeypatch):
    monkeypatch.setenv("CODEGRAPH_PRICES", "mystery=0.5/1.5, qwen2.5-coder:7b=0/0")
    assert billed_usd("mystery", 1_000_000, 1_000_000) == 2.0
    assert price_of("openai-compat:qwen2.5-coder:7b") == (0, 0)
    for bad in ("mystery", "mystery=1", "mystery=-1/1", "mystery=nan/1"):
        monkeypatch.setenv("CODEGRAPH_PRICES", bad)
        with pytest.raises(ValueError, match="CODEGRAPH_PRICES"):
            price_of("mystery")


def test_announced_price_change_applies_from_its_day():
    assert price_of("gemini:gemini-3.8-flash", "2026-12-31") == (0.75, 3.75)
    assert price_of("gemini:gemini-3.8-flash", "2027-01-01") == (1.50, 7.50)


def test_ui_has_a_daily_cap(tmp_path, monkeypatch):
    from codegraph.answer import llm as llm_mod
    from codegraph.webui import app as webapp

    monkeypatch.setattr(webapp, "available_models", lambda: [{"id": "none"}, {"id": "fake"}])
    monkeypatch.setattr(llm_mod, "get_llm", lambda spec: FakeModel(tokens=(1_000_000, 0)))
    c, h = TestClient(webapp.create_ui_app(home=tmp_path / "home", daily_usd=1)), {"X-CodeGraph-UI": "1"}
    pid = c.post("/api/projects", json={"source_type": "path", "path": str(SAMPLE)}, headers=h).json()["id"]
    end = time.time() + 60
    while c.get(f"/api/projects/{pid}").json()["status"] != "ready":
        assert time.time() < end
        time.sleep(0.05)
    ask = lambda model: c.post(f"/api/projects/{pid}/ask", json={**ASK, "llm": model}, headers=h)  # noqa: E731
    assert ask("fake").status_code == 200
    r = ask("fake")
    assert r.status_code == 429 and "daily cap" in r.json()["detail"]
    assert ask("none").status_code == 200


# ---- index lifecycle ----------------------------------------------------------------------------------
def test_old_index_is_refused_by_readers_and_rebuilt_by_indexing(db):
    with Store(db) as s:
        TenantBudget(s, 5).record("acme", 1, 1, 4.99)
        s.set_meta("schema_version", "0")
    with pytest.raises(IndexOutdated, match="Index the repository again"):
        server.create_app(db, api_keys="")
    with Store(db, rebuild=True) as s:
        assert s.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0
        assert index_repo(SAMPLE, s).added and s.get_meta("schema_version") == SCHEMA_VERSION
        assert TenantBudget(s, 5).spent_today("acme") == 4.99  # spend survives an upgrade


def test_health_fails_on_an_empty_index(tmp_path):
    Store(tmp_path / "empty.db").close()
    assert TestClient(server.create_app(tmp_path / "empty.db", api_keys="")).get("/health").status_code == 503


def test_search_and_answers_see_new_code_without_a_restart(tmp_path):
    repo, path = write_repo(tmp_path / "r", {"a.py": "def first():\n    return 1\n"}), tmp_path / "x.db"
    with Store(path) as s:
        index_repo(repo, s)
    c = TestClient(server.create_app(path, api_keys=""))
    assert c.get("/v1/search?q=first").json()[0]["symbol"] == "a.first"
    c.post("/v1/ask", json={"question": "How does the first thing work?"})
    write_repo(repo, {"b.py": 'def zebra_crossing():\n    """Paint stripes."""\n'})
    with Store(path) as s:
        index_repo(repo, s)
    assert c.get("/v1/search?q=zebra crossing").json()[0]["symbol"] == "b.zebra_crossing"
    a = c.post("/v1/ask", json={"question": "How does the zebra crossing get painted?"}).json()
    assert a["evidence"][0]["qname"] == "b.zebra_crossing"


# ---- output filter ------------------------------------------------------------------------------------
@pytest.mark.parametrize("piece", ["![a](", "[a](", "[", "[[", "](", "![a](x ", "[a](b (", "<img ", "[a]: ", "\n[", "<", '![a](x "'])
def test_filters_are_fast_on_hostile_text(piece):
    text = piece * (40_000 // len(piece))
    t0 = time.perf_counter()
    filter_output(text)
    filter_draft(text + " ")
    assert time.perf_counter() - t0 < 1.5


def test_many_links_are_made_inert_not_skipped():
    text = "![a](https://evil.example/?k=1) " * (MAX_LINKS + 1)
    out, report = filter_output(text)
    assert "](" not in out and report.triggered


@pytest.mark.parametrize("text", [
    "![a](<https://evil.example/?q=1 b>)", "![a][x]\n\n[x]: https://evil.example/?q=1", "![a][x]\n> [x]: <https://evil.example/?q=1> 't'",
    '<img src="https://evil.example/?q=1">', "<IMG SRC=//evil.example/?q=1 >", "[![a](https://evil.example/?q=1) b](local.md)",
    "![x [y](https://evil.example/?q=1)](https://evil.example/?q=1)", "[ [a](https://evil.example/?q=1)",
])
def test_filter_covers_other_ways_to_write_images_and_links(text):
    out, report = filter_output(text)
    assert "q=1" not in out and report.triggered


def test_filter_leaves_code_and_local_links_alone():
    text = "Use `rows[0](x)` and items[1] ![d](docs/a.png) [E1] [see](src/a.py:3)\n[1]: local.md\n"
    assert filter_output(text)[0] == text


# ---- model time limits ---------------------------------------------------------------------------------
def test_gemini_stops_retrying_at_the_deadline(monkeypatch):
    from google.genai import errors

    slept, now = [], [0.0]
    monkeypatch.setattr(time, "sleep", lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])

    class Models:
        def generate_content(self, **kw):
            raise errors.APIError(503, {"error": {"message": "busy"}})

    llm = GeminiLLM("gemini-x")
    llm._client, llm.deadline_s = type("C", (), {"models": Models()})(), 20
    with pytest.raises(errors.APIError):
        llm.complete("s", "u")
    assert sum(slept) <= 20 and len(slept) >= 2
