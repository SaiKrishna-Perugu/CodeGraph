"""Deterministic call resolution: callee expression -> repository symbol, with a confidence label.

Resolution order for a call site in file F, enclosing symbol S, expression `head.rest...`:

1. `self.x` / `cls.x`        -> method on the enclosing class, then its bases (MRO-ish walk)
2. typed local variable       -> `x = Foo()`, `x: Foo`, `def f(x: Foo)`, `with Foo() as x` then `x.m()`
3. lexical scope              -> nested defs of enclosing functions, then module-level names of F
4. import bindings of F       -> fully qualified target, chasing package re-exports and star imports
5. builtins / third-party     -> no edge, labelled 'builtin' / 'external'
6. unique short-name fallback -> only if exactly one function/method/class in the repo has that name,
                                 and never for names that are also methods of builtin types (join, get…)

Confidence labels, strongest first:
    exact | import | inherited | inferred | heuristic        (resolved: an edge exists)
    builtin | external | ambiguous | unresolved              (no edge)
Calling a class resolves to its `__init__` when one exists (constructor edge).
"""

from __future__ import annotations

import builtins
from collections import defaultdict
from dataclasses import dataclass

from codegraph.store import Store

RESOLVED = ("exact", "import", "inherited", "inferred", "heuristic")
_BUILTINS = frozenset(dir(builtins))
# Method names of builtin types: a receiver-less guess on these is wrong far more often than right.
_BUILTIN_METHODS = frozenset(
    name
    for typ in (str, bytes, bytearray, list, dict, set, frozenset, tuple, int, float, complex, memoryview)
    for name in dir(typ)
    if not name.startswith("_")
) | {"close", "read", "write", "readline", "readlines", "seek", "tell", "flush", "open", "send", "run", "start", "stop"}
_MAX_CHASE = 8


@dataclass(frozen=True)
class _Sym:
    kind: str
    path: str
    parent: str | None


class Resolver:
    def __init__(self, store: Store) -> None:
        self.symbols: dict[str, _Sym] = {}
        self.by_name: dict[str, list[str]] = defaultdict(list)
        for r in store.all_symbols():
            self.symbols[r["qname"]] = _Sym(r["kind"], r["path"], r["parent"])
            if r["kind"] != "module":
                self.by_name[r["name"]].append(r["qname"])
        self.imports: dict[str, dict[str, str]] = defaultdict(dict)
        self.star: dict[str, list[str]] = defaultdict(list)
        for r in store.all_imports():
            if r["binding"].startswith("*"):
                self.star[r["path"]].append(r["target"])
            else:
                self.imports[r["path"]][r["binding"]] = r["target"]
        self.bases: dict[str, list[str]] = defaultdict(list)
        for r in store.all_bases():
            self.bases[r["class_qname"]].append(r["expr"])
        self.var_types: dict[tuple[str, str], str] = {(r["scope"], r["var"]): r["type_expr"] for r in store.all_var_types()}
        self.module_path: dict[str, str] = {r["module"]: r["path"] for r in store.all_files()}

    # ---- public -----------------------------------------------------------------------------
    def resolve(self, path: str, src: str, expr: str) -> tuple[str | None, str]:
        if expr.startswith("!."):
            return None, "builtin"
        if expr.startswith("~."):
            return self._heuristic(expr[2:], receiver=True)
        head, *rest = expr.split(".")

        if head in ("self", "cls"):
            cls = self._enclosing_class(src)
            if cls and len(rest) == 1:
                hit = self._member(cls, rest[0], set())
                if hit:
                    return hit
            return self._heuristic(rest[-1], receiver=True) if rest else (None, "unresolved")

        if rest:
            typed = self._typed_receiver(path, src, head, rest)
            if typed is not None:
                return typed

        base, conf = self._bind(path, src, head)
        if base is None:
            if head in _BUILTINS and not rest:
                return None, "builtin"
            return self._heuristic(rest[-1] if rest else head, receiver=bool(rest))
        if conf == "import" and not self._internal(base):
            return None, "external"  # e.g. os.path.join: never guess a repo symbol for a third-party call

        target = self.canonical(".".join([base, *rest]))
        if target in self.symbols:
            return self._constructor(target), conf
        if rest:
            # `Class.method` / `module.Class.method` where the method is inherited
            owner = self.canonical(".".join([base, *rest[:-1]]))
            if self._kind(owner) == "class":
                hit = self._member(owner, rest[-1], set())
                if hit:
                    return hit[0], "inherited" if hit[1] == "inherited" else conf
            return self._heuristic(rest[-1], receiver=True)
        return None, "unresolved"

    def canonical(self, target: str, depth: int = 0) -> str:
        """Follow package re-exports and star imports: 'pkg.Client' -> 'pkg._client.Client'."""
        if target in self.symbols or depth > _MAX_CHASE:
            return target
        parts = target.split(".")
        for i in range(len(parts) - 1, 0, -1):
            module = ".".join(parts[:i])
            path = self.module_path.get(module)
            if path is None:
                continue
            tail = parts[i + 1 :]
            nxt = self.imports[path].get(parts[i])
            if nxt is not None:
                return self.canonical(".".join([nxt, *tail]), depth + 1)
            for star in self.star.get(path, []):
                cand = self.canonical(".".join([star, parts[i], *tail]), depth + 1)
                if cand in self.symbols:
                    return cand
            return target
        return target

    # ---- helpers ----------------------------------------------------------------------------
    def _internal(self, target: str) -> bool:
        parts = target.split(".")
        return any(".".join(parts[:i]) in self.module_path for i in range(len(parts), 0, -1))

    def _kind(self, qname: str) -> str | None:
        sym = self.symbols.get(qname)
        return sym.kind if sym else None

    def _constructor(self, qname: str) -> str:
        if self._kind(qname) == "class":
            hit = self._member(qname, "__init__", set())
            if hit:
                return hit[0]
        return qname

    def _enclosing_class(self, src: str) -> str | None:
        q: str | None = src
        while q:
            sym = self.symbols.get(q)
            if sym is None:
                return None
            if sym.kind == "class":
                return q
            q = sym.parent
        return None

    def _scopes(self, src: str):
        """src, then enclosing function scopes, then the module (class bodies are skipped, as in Python)."""
        q: str | None = src
        while q:
            sym = self.symbols.get(q)
            if sym is None:
                return
            if sym.kind != "class" or q == src:
                yield q
            q = sym.parent

    def _typed_receiver(self, path: str, src: str, var: str, rest: list[str]) -> tuple[str | None, str] | None:
        for scope in self._scopes(src):
            type_expr = self.var_types.get((scope, var))
            if type_expr is None:
                continue
            thead, *trest = type_expr.split(".")
            base, conf = self._bind(path, scope, thead)
            if base is None:
                return (None, "builtin") if thead in _BUILTINS and not trest else None
            if conf == "import" and not self._internal(base):
                return None, "external"  # x = requests.Session(); x.get() is a third-party call
            cls = self.canonical(".".join([base, *trest]))
            if self._kind(cls) == "class" and len(rest) == 1:
                hit = self._member(cls, rest[0], set())
                if hit:
                    return hit[0], "inferred"
            return None  # known variable, but the type/member is not resolvable statically: fall through
        return None

    def _bind(self, path: str, src: str, name: str) -> tuple[str | None, str]:
        """Resolve a bare name through lexical scopes, then the file's imports, then its star imports."""
        for scope in self._scopes(src):
            cand = f"{scope}.{name}"
            if cand in self.symbols:
                return cand, "exact"
        target = self.imports.get(path, {}).get(name)
        if target is not None:
            return target, "import"
        for star in self.star.get(path, []):
            cand = self.canonical(f"{star}.{name}")
            if cand in self.symbols:
                return cand, "import"
        return None, "unresolved"

    def _member(self, cls: str, name: str, seen: set[str], inherited: bool = False) -> tuple[str, str] | None:
        if cls in seen or len(seen) > 32:
            return None
        seen.add(cls)
        cand = f"{cls}.{name}"
        if cand in self.symbols:
            return cand, "inherited" if inherited else "exact"
        sym = self.symbols.get(cls)
        if sym is None:
            return None
        for expr in self.bases.get(cls, []):
            head, *rest = expr.split(".")
            base, _ = self._bind(sym.path, sym.parent or cls, head)
            if base is None:
                continue
            base_q = self.canonical(".".join([base, *rest]))
            if self._kind(base_q) == "class":
                hit = self._member(base_q, name, seen, True)
                if hit:
                    return hit
        return None

    def _heuristic(self, name: str, receiver: bool) -> tuple[str | None, str]:
        if name.startswith("__") and name.endswith("__"):
            return None, "unresolved"
        cands = self.by_name.get(name, [])
        if receiver and name in _BUILTIN_METHODS:
            return None, "ambiguous" if cands else "unresolved"
        if len(cands) == 1:
            return self._constructor(cands[0]), "heuristic"
        return None, "ambiguous" if cands else "unresolved"
