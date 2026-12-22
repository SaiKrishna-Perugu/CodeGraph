import subprocess
from pathlib import Path

import pytest

from codegraph import discovery
from codegraph.discovery import discover, preview, scan
from codegraph.indexer import index_repo
from codegraph.store import Store


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                   cwd=cwd, check=True, capture_output=True)


def write(root: Path, *paths: str) -> None:
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text("def f():\n    return 1\n")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    write(root, "main.py", "tests/test_a.py", "knowledge/projects/x/a.py", "knowledge/b.py", ".venv/lib/v.py")
    (root / ".env").write_text("API_KEY=do-not-read\n")
    (root / "app.log").write_text("log\n")
    (root / ".gitignore").write_text("knowledge/\n.env\n*.log\n")
    return root


@pytest.mark.parametrize("is_repo", [True, False])
def test_gitignored_folders_are_not_indexed_with_or_without_a_repository(project, is_repo):
    if is_repo:
        git(project, "init", "-q")
    before = sorted(p.as_posix() for p in project.rglob("*") if ".git/" not in p.as_posix())
    d = scan(project)
    assert d.files == ["main.py", "tests/test_a.py"]  # untracked files count, like `git status`
    assert d.ignored == ["knowledge/b.py", "knowledge/projects/x/a.py"]
    assert ".venv" in d.skipped_dirs and d.gitignore_applied
    assert sorted(p.as_posix() for p in project.rglob("*") if ".git/" not in p.as_posix()) == before


def test_nested_rules_negation_and_tracked_files_follow_git(project):
    write(project, "gen/a.py", "gen/keep.py", "old_tracked.py")
    (project / "gen" / ".gitignore").write_text("*.py\n!keep.py\n")
    git(project, "init", "-q")
    git(project, "add", "old_tracked.py")
    with (project / ".gitignore").open("a") as f:
        f.write("old_tracked.py\n")
    files = discover(project)
    assert "gen/keep.py" in files and "gen/a.py" not in files
    assert "old_tracked.py" in files  # tracked beats ignored


def test_nested_repositories_use_their_own_rules(project):
    for inner in ("libs/inner", "knowledge/clone"):
        write(project, f"{inner}/ok.py", f"{inner}/secret/no.py")
        (project / inner / ".gitignore").write_text("secret/\n")
        git(project / inner, "init", "-q")
    git(project, "init", "-q")
    files = discover(project)
    assert "libs/inner/ok.py" in files and "libs/inner/secret/no.py" not in files
    assert not any(f.startswith("knowledge/") for f in files)  # the outer repository ignores the whole clone


def test_submodules_are_indexed_with_their_own_rules(project, tmp_path):
    lib = tmp_path / "lib"
    write(lib, "ok.py")
    (lib / ".gitignore").write_text("tmp/\n")
    git(lib, "init", "-q")
    git(lib, "add", ".")
    git(lib, "commit", "-qm", "x")
    git(project, "init", "-q")
    git(project, "-c", "protocol.file.allow=always", "submodule", "add", "-q", lib.as_posix(), "vendor/lib")
    write(project, "vendor/lib/tmp/no.py")
    files = discover(project)
    assert "vendor/lib/ok.py" in files and "vendor/lib/tmp/no.py" not in files and "main.py" in files


def test_outer_repository_that_ignores_the_folder_does_not_hide_it(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("*\n")  # e.g. a versioned home directory
    root = tmp_path / "work"
    write(root, "main.py", "skip/a.py")
    (root / ".gitignore").write_text("skip/\n")
    assert discover(root) == ["main.py"]


def test_repository_config_cannot_run_programs(project):
    git(project, "init", "-q")
    marker = project / "pwned"
    git(project, "config", "core.fsmonitor", f"touch '{marker.as_posix()}'")
    assert discover(project) == ["main.py", "tests/test_a.py"]
    assert not marker.exists()


def test_missing_git_is_reported_not_hidden(project, monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(discovery.subprocess, "run", no_git)
    d = scan(project)
    assert not d.gitignore_applied and "knowledge/b.py" in d.files


def test_exclude_and_reindex_remove_files_from_the_index(project, tmp_path):
    (project / ".gitignore").unlink()
    with Store(tmp_path / "i.db") as store:
        assert len(index_repo(project, store).added) == 4
        (project / ".gitignore").write_text("knowledge/\n")
        r = index_repo(project, store)
        assert r.deleted == ["knowledge/b.py", "knowledge/projects/x/a.py"] and r.ignored == 2
        assert index_repo(project, store, exclude=["tests\\"]).deleted == ["tests/test_a.py"]
        assert list(store.file_hashes()) == ["main.py"]


def test_preview_counts_two_levels(project):
    write(project, "src/pkg/a.py", "src/pkg/deep/b.py", "src/c.py", "testsuite/d.py")
    p = preview(project)
    assert {f["path"]: f["files"] for f in p["folders"]} == {"src": 3, "src/pkg": 2, "tests": 1, "testsuite": 1}
    assert p["total"] == 6 and p["top_level_files"] == 1
    assert p["ignored"] == [{"path": "knowledge/", "files": 2}]
    assert p["skipped_dirs"] == [".venv"]
    assert "tests/test_a.py" not in scan(project, ["tests"]).files
    assert "testsuite/d.py" in scan(project, ["tests"]).files  # a folder name is not a prefix match
