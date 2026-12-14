"""Ground truth for the call graph from runtime tracing.

Static resolution claims "A calls B". Running the repository's own test suite under a profiler
records which repo functions *actually* called which. Comparing the two gives:

* recall    = static edges confirmed at runtime / runtime edges
              (how much real behaviour the static graph captures)
* precision = among static edges whose caller actually ran, the fraction observed at runtime
              (a lower bound: an edge can be real but unexercised by the tests)

reported overall and per confidence label, so each resolution strategy is justified by data.

WARNING: this executes the target repository's code. Only run it on trusted repositories,
inside a container or throwaway virtualenv. The indexer itself never executes code.
"""

from __future__ import annotations

import sys
import threading
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from types import CodeType

from codegraph.parser import module_name
from codegraph.resolver import RESOLVED
from codegraph.store import Store

Edge = tuple[str, str]


class CallTracer:
    """Collects (caller qname, callee qname) pairs for functions defined under `repo_root`."""

    def __init__(self, repo_root: str | Path) -> None:
        self.root = Path(repo_root).resolve()
        self.edges: set[Edge] = set()
        self._names: dict[CodeType, str | None] = {}

    def _qname(self, code: CodeType) -> str | None:
        try:
            return self._names[code]
        except KeyError:
            pass
        name = None
        try:
            rel = Path(code.co_filename).resolve().relative_to(self.root).as_posix()
        except (ValueError, OSError):
            rel = None
        if rel and rel.endswith(".py"):
            module = module_name(rel)[0]
            qual = getattr(code, "co_qualname", code.co_name).replace("<locals>.", "")
            name = module if qual == "<module>" else f"{module}.{qual}"
        self._names[code] = name
        return name

    def _profile(self, frame, event, arg):  # noqa: ANN001
        if event != "call" or frame.f_back is None:
            return
        callee = self._qname(frame.f_code)
        if callee is None:
            return
        # Generator resumption also fires 'call'; only count the frame that created the call.
        caller_frame = frame.f_back
        caller = self._qname(caller_frame.f_code)
        if caller is not None and caller != callee:
            self.edges.add((caller, callee))

    def run(self, fn: Callable[[], object]) -> object:
        sys.setprofile(self._profile)
        threading.setprofile(self._profile)
        try:
            return fn()
        finally:
            sys.setprofile(None)
            threading.setprofile(None)  # type: ignore[arg-type]


def compare(store: Store, runtime: set[Edge]) -> dict:
    kinds = dict(store.conn.execute("SELECT qname, kind FROM symbols").fetchall())
    # Class-body execution and frames we never index (lambdas, comprehensions) are not call edges.
    truth = {(a, b) for a, b in runtime if kinds.get(a) not in (None, "class") and kinds.get(b) not in (None, "class")}
    static_rows = store.conn.execute(
        f"SELECT DISTINCT src, dst, confidence FROM calls WHERE confidence IN ({','.join('?' * len(RESOLVED))})", RESOLVED
    ).fetchall()
    static: dict[Edge, str] = {}
    for r in static_rows:
        edge = (r["src"], r["dst"])
        # keep the strongest label if several call sites produce the same edge
        if edge not in static or RESOLVED.index(r["confidence"]) < RESOLVED.index(static[edge]):
            static[edge] = r["confidence"]

    executed = {a for a, _ in truth} | {b for _, b in truth}
    hit = {e for e in static if e in truth}
    judged = {e: c for e, c in static.items() if e[0] in executed}

    per_conf: dict[str, dict] = {}
    totals, confirmed = Counter(judged.values()), Counter(c for e, c in judged.items() if e in truth)
    for conf in RESOLVED:
        if totals[conf]:
            per_conf[conf] = {
                "edges_with_executed_caller": totals[conf],
                "confirmed": confirmed[conf],
                "precision_lower_bound": round(confirmed[conf] / totals[conf], 4),
            }

    missed_by_caller: dict[str, list[str]] = defaultdict(list)
    for a, b in sorted(truth - set(static)):
        missed_by_caller[a].append(b)
    return {
        "runtime_edges": len(truth),
        "static_edges": len(static),
        "recall": round(len(hit) / len(truth), 4) if truth else None,
        "precision_lower_bound": round(len(hit & set(judged)) / len(judged), 4) if judged else None,
        "by_confidence": per_conf,
        "sample_missed": {k: v[:5] for k, v in list(missed_by_caller.items())[:15]},
    }


def trace_pytest(repo: str | Path, pytest_args: list[str]) -> set[Edge]:
    """Run the repo's tests in-process under the tracer. Requires the repo's dependencies installed."""
    import pytest  # dev dependency

    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    tracer = CallTracer(repo)
    tracer.run(lambda: pytest.main(["-q", "-p", "no:cacheprovider", *pytest_args, str(repo)]))
    return tracer.edges
