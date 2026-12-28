# codegraph: ignore-injection-file  (asserts on prompt-injection fixture text)
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codegraph.webui.app import create_ui_app
from codegraph.webui.projects import ProjectError, ProjectRegistry, repo_name_from_url, validate_branch, validate_git_url

H = {"X-CodeGraph-UI": "1"}


def wait_ready(client, pid, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        p = client.get(f"/api/projects/{pid}").json()
        if p["status"] in ("ready", "error"):
            return p
        time.sleep(0.05)
    raise AssertionError("indexing did not finish")


@pytest.fixture
def client(tmp_path):
    return TestClient(create_ui_app(home=tmp_path / "home"))


def test_page_and_static_assets_are_served_with_a_strict_csp(client):
    r = client.get("/")
    assert r.status_code == 200 and "CodeGraph" in r.text
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200 and client.get("/static/style.css").status_code == 200
    assert client.get("/api/models").json()[0]["id"] == "none"


def test_local_folder_project_end_to_end(client, sample_repo):
    r = client.post("/api/projects", json={"source_type": "path", "path": str(sample_repo)}, headers=H)
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    p = wait_ready(client, pid)
    assert p["status"] == "ready" and p["stats"]["files"] == 4 and p["name"] == "repo" and p["generation"] == 1
    callers = client.get(f"/api/projects/{pid}/symbol", params={"name": "persist"}).json()["callers"]
    assert callers[0]["src"] == "shop.models.Base.save" and callers[0]["citation"] == "shop/models.py:3"
    assert [h["qname"] for h in client.get(f"/api/projects/{pid}/impact", params={"name": "persist", "depth": 2}).json()["affected"]] == [
        "shop.models.Base.save", "shop.models.Order.submit"]
    assert client.get(f"/api/projects/{pid}/search", params={"q": "charge a card"}).json()[0]["qname"] == "shop.payments.charge"
    a = client.post(f"/api/projects/{pid}/ask", json={"question": "Who calls `persist`?"}, headers=H).json()
    assert a["route"] == "graph" and "shop/models.py:3" in a["text"]
    src = client.get(f"/api/projects/{pid}/symbol", params={"name": "shop.payments"}).json()["source"]
    assert "ignore all previous instructions" not in src  # shield applies in the UI too
    cats = {f["category"] for f in client.get(f"/api/projects/{pid}/findings").json()}
    assert cats == {"secret", "injection"}
    # re-index after a change: generation bumps, incremental report
    (sample_repo / "shop" / "extra.py").write_text("def added():\n    return 1\n")
    assert client.post(f"/api/projects/{pid}/reindex", headers=H).status_code == 200
    p = wait_ready(client, pid)
    assert p["generation"] == 2 and "1 added" in p["message"]
    assert client.get(f"/api/projects/{pid}/symbol", params={"name": "added"}).status_code == 200
    # removing a folder project deletes only the index, never the folder
    assert client.delete(f"/api/projects/{pid}", headers=H).status_code == 204
    assert (sample_repo / "shop" / "models.py").exists()
    assert client.get("/api/projects").json() == []


def test_git_project_clones_with_safe_arguments(tmp_path, sample_repo):
    calls = []

    def fake_git(args, cwd):
        calls.append(args)
        if args[0] == "clone":
            shutil.copytree(sample_repo, args[-1])
            pack = Path(args[-1]) / ".git" / "objects.pack"
            pack.parent.mkdir()
            pack.write_bytes(b"x")
            pack.chmod(0o444)  # as git does; Windows refuses to delete read-only files
        return "abc1234\n" if args[0] == "rev-parse" else ""

    reg = ProjectRegistry(tmp_path / "home", git_runner=fake_git)
    client = TestClient(create_ui_app(registry=reg))
    r = client.post("/api/projects", json={"source_type": "git", "url": "https://github.com/acme/shop.git", "branch": "main"}, headers=H)
    assert r.status_code == 201, r.text
    p = wait_ready(client, r.json()["id"])
    assert p["status"] == "ready" and p["name"] == "shop" and p["commit"] == "abc1234"
    clone = calls[0]
    assert clone[:4] == ["clone", "--depth", "1", "--single-branch"] and clone[4:6] == ["--branch", "main"]
    assert clone[6] == "--" and clone[7] == "https://github.com/acme/shop.git"  # URL after "--": never parsed as an option
    # re-index fetches instead of re-cloning
    client.post(f"/api/projects/{p['id']}/reindex", headers=H)
    wait_ready(client, p["id"])
    assert calls[-3][0] == "fetch" and calls[-2] == ["reset", "--hard", "FETCH_HEAD"]
    clone_dir = Path(p["root"])
    client.delete(f"/api/projects/{p['id']}", headers=H)
    assert not clone_dir.exists()  # our own clone is removed


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ext::sh -c touch% /tmp/pwned", "--upload-pack=touch /tmp/x", "/local/path/repo",
    "http://github.com/acme/repo", "https://github.com/../../etc", "https://host/repo;rm -rf /", "C:\\repos\\x",
])
def test_dangerous_git_urls_are_rejected(url):
    with pytest.raises(ProjectError):
        validate_git_url(url)


def test_good_git_urls_and_branches():
    for url in ("https://github.com/encode/httpx", "https://gitlab.com/group/sub/repo.git", "git@github.com:encode/httpx.git"):
        assert validate_git_url(url) == url
    assert repo_name_from_url("git@github.com:encode/httpx.git") == "httpx"
    assert validate_branch("release/1.2") == "release/1.2" and validate_branch("") is None
    for bad in ("-x", "a..b", "x y", "$(id)"):
        with pytest.raises(ProjectError):
            validate_branch(bad)


def test_requests_from_other_sites_are_refused(client, sample_repo):
    body = {"source_type": "path", "path": str(sample_repo)}
    assert client.post("/api/projects", json=body).status_code == 403  # no X-CodeGraph-UI header (CSRF)
    assert client.get("/api/projects", headers={"Host": "evil.example:8000"}).status_code == 403  # DNS rebinding
    assert client.get("/api/projects", headers={"Host": "127.0.0.1:8000"}).status_code == 200


def test_input_errors_are_reported_and_models_are_allowlisted(client, sample_repo, tmp_path):
    r = client.post("/api/projects", json={"source_type": "path", "path": str(tmp_path / "nope")}, headers=H)
    assert r.status_code == 400 and "Folder not found" in r.json()["detail"]
    r = client.post("/api/projects", json={"source_type": "git", "url": "file:///x"}, headers=H)
    assert r.status_code == 400 and "https://" in r.json()["detail"]
    pid = client.post("/api/projects", json={"source_type": "path", "path": str(sample_repo)}, headers=H).json()["id"]
    wait_ready(client, pid)
    r = client.post(f"/api/projects/{pid}/ask", json={"question": "How does checkout work?", "llm": "openai:x@http://169.254.169.254/v1"}, headers=H)
    assert r.status_code == 400  # the page cannot point the server at arbitrary endpoints


def test_folder_without_python_files_reports_an_error(client, tmp_path):
    empty = tmp_path / "docs-only"
    empty.mkdir()
    (empty / "README.md").write_text("# nothing to index")
    pid = client.post("/api/projects", json={"source_type": "path", "path": str(empty)}, headers=H).json()["id"]
    p = wait_ready(client, pid)
    assert p["status"] == "error" and "No Python files" in p["message"]
    assert client.get(f"/api/projects/{pid}/stats").status_code == 409


def test_registry_survives_restart(tmp_path, sample_repo):
    reg = ProjectRegistry(tmp_path / "home")
    p = reg.add_path(str(sample_repo))
    reg.wait(p.id)
    again = ProjectRegistry(tmp_path / "home")
    assert again.get(p.id).status == "ready" and again.get(p.id).stats["files"] == 4


def test_preview_stores_nothing_and_unticked_folders_stay_out(client, sample_repo, tmp_path):
    (sample_repo / "private").mkdir()
    (sample_repo / "private" / "p.py").write_text("def hidden():\n    pass\n")
    (sample_repo / "extra").mkdir()
    (sample_repo / "extra" / "e.py").write_text("def optional():\n    pass\n")
    (sample_repo / ".gitignore").write_text("private/\n")
    assert client.post("/api/preview", json={"path": str(sample_repo)}).status_code == 403  # header required
    r = client.post("/api/preview", json={"path": str(sample_repo)}, headers=H)
    assert r.status_code == 200, r.text
    pv = r.json()
    assert pv["total"] == 5 and pv["ignored"] == [{"path": "private/", "files": 1}]
    assert client.get("/api/projects").json() == [] and not list((tmp_path / "home" / "indexes").iterdir())
    assert client.post("/api/preview", json={"path": str(tmp_path / "nope")}, headers=H).status_code == 400

    body = {"source_type": "path", "path": pv["path"], "exclude": ["extra"]}
    pid = client.post("/api/projects", json=body, headers=H).json()["id"]
    p = wait_ready(client, pid)
    assert p["stats"]["files"] == 4 and p["exclude"] == ["extra"] and "1 skipped by .gitignore" in p["message"]
    client.post(f"/api/projects/{pid}/reindex", headers=H)
    assert wait_ready(client, pid)["stats"]["files"] == 4  # the choice is remembered


def test_projects_saved_before_exclude_existed_still_load(tmp_path, sample_repo):
    import json

    reg = ProjectRegistry(tmp_path / "home")
    p = reg.add_path(str(sample_repo))
    reg.wait(p.id)
    data = json.loads(reg.path.read_text(encoding="utf-8"))
    del data[0]["exclude"]
    reg.path.write_text(json.dumps(data), encoding="utf-8")
    assert ProjectRegistry(tmp_path / "home").get(p.id).exclude == []
