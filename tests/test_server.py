# codegraph: ignore-injection-file  (asserts on prompt-injection fixture text)
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from codegraph.indexer import index_repo
from codegraph.server import create_app
from codegraph.store import Store

from conftest import FAKE_KEY

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def db(sample_repo, tmp_path):
    path = tmp_path / "api.db"
    with Store(path) as s:
        index_repo(sample_repo, s)
    return path


def test_read_endpoints(db):
    c = TestClient(create_app(db, api_keys=""))
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/v1/symbols/persist/callers").json()
    assert r["symbol"] == "shop.models.persist"
    assert r["callers"][0] == {"src": "shop.models.Base.save", "dst": "shop.models.persist", "path": "shop/models.py",
                               "line": 3, "confidence": "exact", "citation": "shop/models.py:3"}
    assert [x["qname"] for x in c.get("/v1/symbols/persist/impact?depth=2").json()["affected"]] == [
        "shop.models.Base.save", "shop.models.Order.submit"]
    src = c.get("/v1/symbols/shop.payments/source").json()["source"]
    assert FAKE_KEY not in src and "ignore all previous instructions" not in src
    assert c.get("/v1/search", params={"q": "charge a card"}).json()[0]["symbol"] == "shop.payments.charge"
    assert c.get("/v1/symbols/nope_nope/callers").status_code == 404
    assert c.get("/v1/symbols/persist/callers?min_confidence=bogus").status_code == 422


def test_ask_graph_and_extractive(db):
    c = TestClient(create_app(db, api_keys=""))
    a = c.post("/v1/ask", json={"question": "Who calls `persist`?"}).json()
    assert a["route"] == "graph" and "shop/models.py:3" in a["text"]
    b = c.post("/v1/ask", json={"question": "How does checkout charge the card?"}).json()
    assert b["route"] == "extractive" and b["verification"]["ok"] and b["evidence"]
    assert c.post("/v1/ask", json={"question": "x"}).status_code == 422


def test_api_keys_map_to_tenants(db):
    c = TestClient(create_app(db, api_keys="acme:k1,globex:k2"))
    assert c.get("/v1/stats").status_code == 401
    assert c.get("/v1/stats", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/v1/stats", headers={"X-API-Key": "k1"}).json()["files"] == 4
    assert c.get("/health").status_code == 200  # health stays open for load balancers


def test_all_yaml_files_parse():
    """Regression: an unquoted colon in action.yml broke the first CI run on GitHub."""
    files = [ROOT / "action.yml", ROOT / "docker-compose.yml", *sorted((ROOT / ".github" / "workflows").glob("*.yml"))]
    for f in files:
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    assert all(isinstance(v["description"], str) for v in action["inputs"].values())
    scan = next(st["run"] for st in action["runs"]["steps"] if st.get("name") == "Scan")
    assert scan.index("set -f") < scan.index("$CG_EXCLUDE")  # else the shell expands the globs
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["codegraph"]["volumes"][0].endswith(":/repo:ro")
