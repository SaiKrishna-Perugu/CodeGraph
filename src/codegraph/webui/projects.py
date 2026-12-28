"""Project registry for the web UI.

A project is a local folder or a Git repository. Git repositories are shallow-cloned into the
CodeGraph home directory; local folders are indexed in place with read-only access. Each project
gets its own index database. Cloning and indexing run on background threads, and the status is
persisted so the UI can poll it.

Layout under the home directory (default ~/.codegraph, override with CODEGRAPH_HOME):

    projects.json          registry
    indexes/<id>.db        one index per project
    repos/<id>/            shallow clones of Git projects
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from codegraph.discovery import normalize_folders, preview

# https://host[:port]/path(.git)  or  git@host:path(.git). Other transports are refused on purpose:
# file:// would read arbitrary local repositories and ext:: runs arbitrary commands.
_GIT_URL = re.compile(
    r"^(?:https://[A-Za-z0-9.-]+(?::\d{1,5})?/[A-Za-z0-9._~/-]+?|git@[A-Za-z0-9.-]+:[A-Za-z0-9._~/-]+?)(?:\.git)?/?$"
)
_BRANCH = re.compile(r"^[A-Za-z0-9._/-]{1,100}$")
GIT_TIMEOUT_S = 900


class ProjectError(ValueError):
    """Invalid project input (shown to the user as-is)."""


def default_home() -> Path:
    return Path(os.environ.get("CODEGRAPH_HOME") or Path.home() / ".codegraph")


def validate_git_url(url: str) -> str:
    url = url.strip()
    if not _GIT_URL.match(url) or ".." in url:
        raise ProjectError(
            "Use an https:// URL (e.g. https://github.com/org/repo) or git@host:org/repo. "
            "Other transports are not allowed."
        )
    return url


def validate_branch(branch: str | None) -> str | None:
    if branch is None or not branch.strip():
        return None
    branch = branch.strip()
    if not _BRANCH.match(branch) or branch.startswith(("-", "/")) or ".." in branch:
        raise ProjectError("Branch names may contain letters, digits, '.', '_', '-' and '/'.")
    return branch


def repo_name_from_url(url: str) -> str:
    tail = re.split(r"[/:]", url.rstrip("/"))[-1]
    return tail[:-4] if tail.endswith(".git") else tail


@dataclass
class Project:
    id: str
    name: str
    source_type: str  # path | git
    location: str  # the folder path or the Git URL the user gave
    branch: str | None
    root: str  # folder that is indexed
    db: str
    status: str = "queued"  # queued | cloning | updating | indexing | embedding | ready | error
    message: str = ""
    embed: bool = False
    commit: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    indexed_at: float | None = None
    stats: dict = field(default_factory=dict)
    exclude: list[str] = field(default_factory=list)  # folders the user unticked in the preview
    generation: int = 0  # bumped after every successful index (invalidates cached query state)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("db")
        return d


def _remove_clone(clone: Path) -> None:
    """Delete a clone. Git marks its object files read-only, and Windows refuses to delete those."""
    for root, _, files in os.walk(clone):
        for name in files:
            path = os.path.join(root, name)
            try:
                if not os.path.islink(path):  # chmod would follow it out of the clone
                    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass  # rmtree below skips what it cannot delete
    shutil.rmtree(clone, ignore_errors=True)


class ProjectRegistry:
    def __init__(self, home: Path | None = None, git_runner=None) -> None:
        self.home = Path(home or default_home())
        (self.home / "indexes").mkdir(parents=True, exist_ok=True)
        (self.home / "repos").mkdir(parents=True, exist_ok=True)
        self.path = self.home / "projects.json"
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._git = git_runner or run_git
        self._projects: dict[str, Project] = {}
        self._progress: dict[str, tuple[int, int]] = {}  # live only, never persisted
        self.version = 0  # changes whenever snapshot() would: the event stream watches it
        if self.path.exists():
            for d in json.loads(self.path.read_text(encoding="utf-8")):
                p = Project(**d)
                if p.status not in ("ready", "error"):  # interrupted by a restart
                    p.status, p.message = "error", "Interrupted: re-index to retry."
                self._projects[p.id] = p
        self._save()

    # ---- persistence ------------------------------------------------------------------------------
    def _save(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(p) for p in self._projects.values()], indent=1), encoding="utf-8")
            tmp.replace(self.path)
            self.version += 1

    def _update(self, pid: str, **changes) -> Project:
        with self._lock:
            p = self._projects[pid]
            for k, v in changes.items():
                setattr(p, k, v)
            p.updated_at = time.time()
            self._save()
            return p

    # ---- queries ----------------------------------------------------------------------------------
    def list(self) -> list[Project]:
        with self._lock:
            return sorted(self._projects.values(), key=lambda p: p.created_at)

    def snapshot(self) -> list[dict]:
        with self._lock:
            rows = [p.public() for p in self.list()]
            for r in rows:
                done, total = self._progress.get(r["id"], (0, 0))
                r["progress"] = {"done": done, "total": total} if total else None
            return rows

    def _set_progress(self, pid: str, done: int, total: int) -> None:
        with self._lock:
            self._progress[pid] = (done, total)
            self.version += 1

    def get(self, pid: str) -> Project | None:
        with self._lock:
            return self._projects.get(pid)

    def busy(self, pid: str) -> bool:
        t = self._threads.get(pid)
        return bool(t and t.is_alive())

    # ---- commands ---------------------------------------------------------------------------------
    def resolve_folder(self, path: str) -> Path:
        root = Path(path.strip().strip('"')).expanduser()
        if not root.is_dir():
            raise ProjectError(f"Folder not found: {path}")
        root = root.resolve()
        if root == self.home.resolve() or self.home.resolve() in root.parents:
            raise ProjectError("That folder is inside CodeGraph's own data directory.")
        return root

    def preview(self, path: str) -> dict:
        """What add_path would index, by folder. Stores nothing."""
        root = self.resolve_folder(path)
        return {"path": str(root), **preview(root)}

    def add_path(self, path: str, name: str | None = None, embed: bool = False, exclude: Iterable[str] = ()) -> Project:
        root = self.resolve_folder(path)
        return self._create("path", str(root), None, str(root), name or root.name, embed, exclude=exclude)

    def add_git(self, url: str, branch: str | None = None, name: str | None = None, embed: bool = False) -> Project:
        url = validate_git_url(url)
        branch = validate_branch(branch)
        pid = _new_id()
        return self._create("git", url, branch, str(self.home / "repos" / pid), name or repo_name_from_url(url), embed, pid)

    def _create(self, kind, location, branch, root, name, embed, pid=None, exclude=()) -> Project:
        pid = pid or _new_id()
        p = Project(pid, name.strip()[:80] or pid, kind, location, branch, root, str(self.home / "indexes" / f"{pid}.db"),
                    embed=embed, exclude=normalize_folders(exclude))
        with self._lock:
            self._projects[pid] = p
            self._save()
        self._start(pid)
        return p

    def reindex(self, pid: str) -> Project:
        if pid not in self._projects:
            raise KeyError(pid)
        if self.busy(pid):
            raise ProjectError("This project is already being indexed.")
        self._update(pid, status="queued", message="")
        self._start(pid)
        return self._projects[pid]

    def remove(self, pid: str) -> None:
        with self._lock:
            p = self._projects.pop(pid, None)
            self._save()
        if p is None:
            raise KeyError(pid)
        for suffix in ("", "-wal", "-shm"):
            Path(p.db + suffix).unlink(missing_ok=True)
        if p.source_type == "git":  # only ever delete our own clone, never a user's folder
            clone = Path(p.root).resolve()
            if (self.home / "repos").resolve() in clone.parents:
                _remove_clone(clone)

    def wait(self, pid: str, timeout: float = 600) -> Project:
        t = self._threads.get(pid)
        if t:
            t.join(timeout)
        return self._projects[pid]

    # ---- background work --------------------------------------------------------------------------
    def _start(self, pid: str) -> None:
        t = threading.Thread(target=self._work, args=(pid,), name=f"codegraph-index-{pid}", daemon=True)
        self._threads[pid] = t
        t.start()

    def _work(self, pid: str) -> None:
        from codegraph.indexer import index_repo
        from codegraph.queries import GraphQueries
        from codegraph.store import Store

        p = self._projects.get(pid)
        if p is None:
            return
        try:
            if p.source_type == "git":
                clone = Path(p.root)
                if (clone / ".git").exists():
                    self._update(pid, status="updating", message="Fetching the latest commit")
                    self._git(["fetch", "--depth", "1", "origin", *( [p.branch] if p.branch else [] )], cwd=clone)
                    self._git(["reset", "--hard", "FETCH_HEAD"], cwd=clone)
                else:
                    self._update(pid, status="cloning", message=f"Cloning {p.location}")
                    _remove_clone(clone)
                    args = ["clone", "--depth", "1", "--single-branch"]
                    if p.branch:
                        args += ["--branch", p.branch]
                    self._git([*args, "--", p.location, str(clone)], cwd=self.home)
                commit = self._git(["rev-parse", "--short", "HEAD"], cwd=clone).strip() or None
                self._update(pid, commit=commit)
            self._update(pid, status="indexing", message="Parsing and building the call graph")
            with Store(p.db, rebuild=True) as store:
                report = index_repo(p.root, store, exclude=p.exclude, progress=lambda n, m: self._set_progress(pid, n, m))
                self._progress.pop(pid, None)
                if p.embed:
                    self._update(pid, status="embedding", message="Embedding symbol cards (first run downloads the model)")
                    _embed(store)
                stats = GraphQueries(store).stats()
            if not stats.get("files"):
                hint = f" {report.ignored} are excluded by .gitignore." if report.ignored else ""
                raise ProjectError("No Python files found (CodeGraph indexes .py files)." + hint)
            notes = f", {report.ignored} skipped by .gitignore" if report.ignored else ""
            if not report.gitignore_applied:
                notes += ". Git is unavailable, so .gitignore was not applied"
            self._update(
                pid, status="ready", indexed_at=time.time(), stats=stats, generation=p.generation + 1,
                message=f"Indexed in {report.seconds:.1f}s: {len(report.added)} added, {len(report.changed)} changed, "
                        f"{len(report.deleted)} deleted, {report.unchanged} unchanged{notes}",
            )
        except Exception as exc:  # noqa: BLE001 - every failure becomes a visible project status
            self._progress.pop(pid, None)
            self._update(pid, status="error", message=_friendly(exc))


def _embed(store) -> None:
    from codegraph.retrieval.cards import card_text
    from codegraph.retrieval.embed import ensure_embeddings, get_embedder

    embedder = get_embedder("jina-code")
    rows = store.conn.execute("SELECT head, doc, body, sha FROM cards").fetchall()
    ensure_embeddings(store, embedder, [(r["sha"], card_text(r["head"], r["doc"], r["body"])) for r in rows])
    store.set_meta("embed_model", embedder.name)


def run_git(args: list[str], cwd: Path) -> str:
    """Run git non-interactively with dangerous transports disabled."""
    cmd = ["git", "-c", "protocol.ext.allow=never", "-c", "protocol.file.allow=never", *args]
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "SSH_ASKPASS": ""}
    res = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=GIT_TIMEOUT_S)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip().splitlines()
        raise ProjectError("git " + args[0] + " failed: " + (detail[-1] if detail else f"exit {res.returncode}"))
    return res.stdout


def _friendly(exc: Exception) -> str:
    if isinstance(exc, subprocess.TimeoutExpired):
        return "Git timed out. Check the URL and your network."
    if isinstance(exc, FileNotFoundError) and "git" in str(exc).lower():
        return "Git is not installed or not on PATH."
    return str(exc) or type(exc).__name__


def _new_id() -> str:
    return uuid.uuid4().hex[:10]
