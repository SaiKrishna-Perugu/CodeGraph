# codegraph: ignore-injection-file  (asserts on prompt-injection fixture text)
import asyncio

from codegraph.indexer import index_repo
from codegraph.mcp_server import CodeGraphTools, build_server
from codegraph.store import Store

from conftest import FAKE_KEY


def _db(sample_repo, tmp_path):
    db = tmp_path / "mcp.db"
    with Store(db) as s:
        index_repo(sample_repo, s)
    return db


def test_tools(sample_repo, tmp_path):
    t = CodeGraphTools(_db(sample_repo, tmp_path))
    assert "shop.models.Base.save  shop/models.py:3  [exact]" in t.get_callers("persist")
    assert "shop.models.persist" in t.get_callees("Base.save")
    assert "d3 shop.service.checkout" in t.impact_analysis("persist", depth=3)
    src = t.get_source("shop.payments")
    assert FAKE_KEY not in src and "ignore all previous instructions" not in src
    assert "[withheld: possible prompt injection" in src
    assert "No symbol matches" in t.get_callers("nonexistent_thing")
    pack = t.ask_codebase("How does checkout charge the card?")
    assert pack.startswith("Evidence for the question") and "[E1]" in pack
    assert t.ask_codebase("Who calls `persist`?").startswith("`shop.models.persist` has 1 call site")


def test_server_registers_read_only_tools(sample_repo, tmp_path):
    server = build_server(_db(sample_repo, tmp_path))
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"find_symbol", "get_callers", "get_callees", "impact_analysis", "get_source", "search_code", "ask_codebase"}
    assert all(t.annotations.read_only_hint for t in tools)
    result = asyncio.run(server.call_tool("get_callers", {"name": "persist"}))
    assert "shop.models.Base.save" in str(result)
