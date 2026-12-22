"""Which files get indexed.

Only `.py` files are candidates. Vendored, virtualenv, build and hidden folders are never entered, and
everything the project's `.gitignore` excludes is dropped. Git itself evaluates the rules (`git check-ignore`),
so nested `.gitignore` files, negations, `.git/info/exclude` and the user's global excludes behave exactly as
in Git: untracked files count, and a tracked file is kept even if a pattern matches it.

Folders that are not Git repositories still get their `.gitignore` applied, through a throwaway empty
repository in the temp directory. Nothing is ever written to the scanned folder.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__", "build", "dist",
    "site-packages", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".codegraph", ".claude",
}
GIT_TIMEOUT_S = 60


@dataclass
class Discovery:
    files: list[str] = field(default_factory=list)  # repo-relative POSIX paths to index
    ignored: list[str] = field(default_factory=list)  # excluded by .gitignore
    excluded: list[str] = field(default_factory=list)  # excluded by the user's folder choices
    skipped_dirs: list[str] = field(default_factory=list)  # never entered (SKIP_DIRS and hidden folders)
    gitignore_applied: bool = True  # False when git is missing or failed, so no ignore rules were used


def discover(repo: Path, exclude: Iterable[str] = ()) -> list[str]:
    """Repo-relative POSIX paths of the Python files to index."""
    return scan(repo, exclude).files


def scan(repo: str | Path, exclude: Iterable[str] = ()) -> Discovery:
    repo = Path(repo).resolve()
    out = Discovery()
    candidates: list[str] = []
    nested: list[str] = []  # nested repositories and submodules: they have their own ignore rules
    for dirpath, dirnames, filenames in os.walk(repo):
        rel = Path(dirpath).relative_to(repo).as_posix()
        prefix = "" if rel == "." else rel + "/"
        if prefix and os.path.exists(os.path.join(dirpath, ".git")):
            nested.append(rel)
        keep = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        out.skipped_dirs += [prefix + d for d in dirnames if d not in keep]
        dirnames[:] = keep
        candidates += [prefix + f for f in filenames if f.endswith(".py")]

    ignored, out.gitignore_applied = _ignored(repo, candidates, nested)
    folders = normalize_folders(exclude)
    for path in sorted(candidates):
        if path in ignored:
            out.ignored.append(path)
        elif any(path.startswith(f + "/") for f in folders):
            out.excluded.append(path)
        else:
            out.files.append(path)
    out.skipped_dirs.sort()
    return out


def normalize_folders(folders: Iterable[str]) -> list[str]:
    cleaned = {f.replace("\\", "/").strip().strip("/") for f in folders}
    return sorted(f for f in cleaned if f)


def preview(repo: str | Path) -> dict:
    """What indexing `repo` would read, by folder (two levels deep). Reads file names only, stores nothing."""
    d = scan(repo)
    counts: Counter[str] = Counter()
    for path in d.files:
        parts = path.split("/")[:-1]
        for depth in range(1, min(len(parts), 2) + 1):
            counts["/".join(parts[:depth])] += 1
    ignored = Counter(p.split("/")[0] + "/" if "/" in p else p for p in d.ignored)
    return {
        "total": len(d.files),
        "top_level_files": sum("/" not in p for p in d.files),
        "folders": [{"path": p, "files": counts[p]} for p in sorted(counts, key=lambda p: p.split("/"))],
        "ignored_total": len(d.ignored),
        "ignored": [{"path": p, "files": n} for p, n in ignored.most_common()],
        "skipped_dirs": [p for p in d.skipped_dirs if "/" not in p and p != "__pycache__"],
        "gitignore_applied": d.gitignore_applied,
    }


# ---- git ------------------------------------------------------------------------------------------------
def _ignored(repo: Path, paths: list[str], nested: list[str]) -> tuple[set[str], bool]:
    """Paths (relative to `repo`) that ignore rules exclude, and whether the rules could be evaluated."""
    # Split off the outermost nested repositories: git refuses paths inside a submodule, and an ignored
    # nested repository is ignored as a whole.
    roots: list[str] = []
    for n in sorted(nested):
        if not any(n.startswith(r + "/") for r in roots):
            roots.append(n)
    inner: dict[str, list[str]] = {r: [] for r in roots}
    own: list[str] = []
    for p in paths:
        root = next((r for r in roots if p.startswith(r + "/")), None)
        (own if root is None else inner[root]).append(p)
    if not paths:
        return set(), True

    hits = _check_ignore(repo, own + [r for r in roots if inner[r]])
    if hits is None:
        return set(), False
    ignored, applied = {p for p in own if p in hits}, True
    for root, files in inner.items():
        if root in hits:
            ignored.update(files)
        elif files:
            cut = len(root) + 1
            deeper = [n[cut:] for n in nested if n.startswith(root + "/")]
            sub, ok = _ignored(repo / root, [f[cut:] for f in files], deeper)
            ignored.update(f"{root}/{p}" for p in sub)
            applied = applied and ok
    return ignored, applied


def _check_ignore(repo: Path, paths: list[str]) -> set[str] | None:
    """The subset of `paths` git ignores, or None if git cannot tell."""
    if not paths:
        return set()
    try:
        # If an outer repository (say, a versioned home directory) ignores this whole folder, its rules would
        # drop every file the user explicitly pointed at. Only the folder's own rules apply then.
        if (repo / ".git").exists() or _git(["check-ignore", "-q", "--", str(repo)], repo).returncode == 1:
            hits = _run_check(repo, paths)
            if hits is not None:
                return hits
        with tempfile.TemporaryDirectory(prefix="codegraph-ignore-") as tmp:
            git_dir = str(Path(tmp) / "empty.git")
            if _git(["init", "-q", "--bare", "--template=", git_dir], Path(tmp)).returncode != 0:
                return None
            return _run_check(repo, paths, {"GIT_DIR": git_dir, "GIT_WORK_TREE": str(repo)})
    except (OSError, subprocess.TimeoutExpired):
        return None


def _run_check(repo: Path, paths: list[str], env: dict[str, str] | None = None) -> set[str] | None:
    data = b"".join(os.fsencode(p) + b"\0" for p in paths)
    res = _git(["check-ignore", "-z", "--stdin"], repo, data, env)
    if res.returncode not in (0, 1):  # 0: some are ignored, 1: none are
        return None
    return {os.fsdecode(p) for p in res.stdout.split(b"\0") if p}


def _git(args: list[str], cwd: Path, data: bytes = b"", env: dict[str, str] | None = None):
    # Inherited GIT_* variables (set inside hooks) would point git at another repository. fsmonitor is off
    # because a repository's own config can name a program for it, and scanned repositories are untrusted.
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-c", "core.fsmonitor=false", *args], cwd=str(cwd), env={**clean, **(env or {})},
        input=data, capture_output=True, timeout=GIT_TIMEOUT_S,
    )
