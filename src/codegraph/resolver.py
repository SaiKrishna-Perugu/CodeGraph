"""Deterministic call resolution: callee expression -> repository symbol, with a confidence label.

Resolution order for a call site in file F, enclosing symbol S, expression `head.rest...`:

1. `self.x` / `cls.x`        -> method on the enclosing class, then its bases (MRO-ish walk)
2. typed receiver             -> `x = Foo()`, `x: Foo`, `def f(x: Foo)`, `with Foo() as x` then `x.m()`;
                                 also through attributes (`self.client.m()`) and return annotations
3. lexical scope              -> nested defs of enclosing functions, then module-level names of F
4. import bindings of F       -> fully qualified target, chasing package re-exports and star imports
5. builtins / third-party     -> no edge, labelled 'builtin' / 'external'
6. unique short-name fallback -> only if exactly one function/method/class in the repo has that name,
                                 and never for names that are also methods of builtin types (join, get…)

Implicit calls (`with x`, `x[k]`, `k in x`, `x.prop`) are resolved from the receiver's type only, never guessed.

Confidence labels, strongest first:
    exact | import | inherited | inferred | implicit | heuristic   (resolved: an edge exists)
    builtin | external | ambiguous | unresolved | untyped          (no edge; untyped = implicit, not known to be a call)
Calling a class resolves to its `__init__` when one exists (constructor edge).
"""

from __future__ import annotations

import builtins
from collections import defaultdict
from dataclasses import dataclass

from codegraph.store import Store

RESOLVED = ("exact", "import", "inherited", "inferred", "implicit", "heuristic")
_BUILTINS = frozenset(dir(builtins))
# Method names of builtin types: a receiver-less guess on these is wrong far more often than right.
_BUILTIN_METHODS = frozenset(
    name
    for typ in (str, bytes, bytearray, list, dict, set, frozenset, tuple, int, float, complex, memoryview)
    for name in dir(typ)
    if not name.startswith("_")
) | {"close", "read", "write", "readline", "readlines", "seek", "tell", "flush", "open", "send", "run", "start", "stop"}
_MAX_CHASE = 8
_MAX_TYPE_STEPS = 6
# What Python calls when the first method is missing.
_FALLBACK = {
    "__bool__": "__len__", "__contains__": "__iter__", "__iter__": "__getitem__", "__ne__": "__eq__", "__str__": "__repr__",
}


@dataclass(frozen=True)
class _Sym:
    kind: str
    path: str
    parent: str | None
    is_property: bool = False


class Resolver:
    def __init__(self, store: Store) -> None:
        self.symbols: dict[str, _Sym] = {}
        self.by_name: dict[str, list[str]] = defaultdict(list)
        for r in store.all_symbols():
            self.symbols[r["qname"]] = _Sym(r["kind"], r["path"], r["parent"], bool(r["is_property"]))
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
        if expr.startswith("%"):
            return self._implicit(path, src, *expr[1:].rsplit(".", 1))
        if expr.startswith("~."):
            return self._heuristic(expr[2:], receiver=True)
        head, *rest = expr.split(".")

        if head in ("self", "cls"):
            cls = self._enclosing_class(src)
            if cls and len(rest) == 1:
                hit = self._member(cls, rest[0], set())
                if hit:
                    return hit
            elif rest:
                hit = self._typed_member(path, src, [head, *rest])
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
            hit = self._typed_member(path, src, [var, *rest])
            if hit:
                return hit
            if not type_expr or type_expr.startswith("="):
                return None
            thead, *trest = type_expr.split(".")
            base, conf = self._bind(path, scope, thead)
            if base is None:
                return (None, "builtin") if thead in _BUILTINS and not trest else None
            if conf == "import" and not self._internal(base):
                return None, "external"  # x = requests.Session(); x.get() is a third-party call
            return None  # known variable, but the type/member is not resolvable statically: fall through
        return None

    def _typed_member(self, path: str, src: str, parts: list[str]) -> tuple[str, str] | None:
        """`a.b.m()` -> method m on the class of `a.b`."""
        owner = self._type_of(path, src, parts[:-1], 0)
        hit = self._member(owner, parts[-1], set()) if owner else None
        return (hit[0], "inferred") if hit else None

    def _implicit(self, path: str, src: str, receiver: str, name: str) -> tuple[str | None, str]:
        owner = self._class_of_hint(path, src, receiver, 0)
        while owner and name:
            hit = self._member(owner, name, set())
            if hit:
                if name.startswith("__") or self.symbols[hit[0]].is_property:
                    return hit[0], "implicit"
                break  # a method that is passed around, not called
            name = _FALLBACK.get(name, "")
        return None, "untyped"

    # ---- types: every step needs a hint in the code; `None` = unknown --------------------------
    def _type_of(self, path: str, scope: str, parts: list[str], depth: int) -> str | None:
        """Class of the value `head.attr.attr…` as seen from `scope`."""
        head, *attrs = parts
        cls = None
        if head in ("self", "cls"):
            cls = self._enclosing_class(scope)
        else:
            for s in self._scopes(scope):
                hint = self.var_types.get((s, head))
                if hint is not None:
                    cls = self._class_of_hint(path, s, hint, depth + 1)
                    break
        for attr in attrs:
            if cls is None:
                return None
            cls = self._attribute_type(cls, attr, depth + 1)
        return cls

    def _class_of_hint(self, path: str, scope: str, hint: str, depth: int, owner: str | None = None) -> str | None:
        if not hint or depth > _MAX_TYPE_STEPS:
            return None
        if hint.startswith("="):
            return self._type_of(path, scope, hint[1:].split("."), depth)
        if hint in ("Self", "typing.Self"):
            return owner or self._enclosing_class(scope)
        *prefix, last = hint.split(".")
        if prefix:  # `x.make()`: a method of a typed receiver
            receiver = self._type_of(path, scope, prefix, depth)
            hit = self._member(receiver, last, set()) if receiver else None
            if hit:
                return self._return_type(hit[0], receiver, depth)
        head, *rest = hint.split(".")
        base, _ = self._bind(path, scope, head)
        if base is None:
            return None
        target = self.canonical(".".join([base, *rest]))
        kind = self._kind(target)
        if kind == "class":
            return target
        return self._return_type(target, None, depth) if kind in ("function", "method") else None

    def _return_type(self, fn: str, owner: str | None, depth: int) -> str | None:
        return self._class_of_hint(self.symbols[fn].path, fn, self.var_types.get((fn, "->"), ""), depth + 1, owner)

    def _attribute_type(self, cls: str, attr: str, depth: int) -> str | None:
        for c in self._mro(cls, set()):
            hint = self.var_types.get((c, attr))
            if hint is not None:
                return self._class_of_hint(self.symbols[c].path, c, hint, depth, cls)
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
        for base in self._base_classes(cls):
            hit = self._member(base, name, seen, True)
            if hit:
                return hit
        return None

    def _base_classes(self, cls: str):
        sym = self.symbols.get(cls)
        for expr in self.bases.get(cls, []) if sym else ():
            head, *rest = expr.split(".")
            base, _ = self._bind(sym.path, sym.parent or cls, head)
            if base is not None:
                base_q = self.canonical(".".join([base, *rest]))
                if self._kind(base_q) == "class":
                    yield base_q

    def _mro(self, cls: str, seen: set[str]):
        """`cls`, then its bases, depth first (the same order `_member` uses)."""
        if cls in seen or len(seen) > 32:
            return
        seen.add(cls)
        yield cls
        for base in self._base_classes(cls):
            yield from self._mro(base, seen)

    def _heuristic(self, name: str, receiver: bool) -> tuple[str | None, str]:
        if name.startswith("__") and name.endswith("__"):
            return None, "unresolved"
        cands = self.by_name.get(name, [])
        if receiver and name in _BUILTIN_METHODS:
            return None, "ambiguous" if cands else "unresolved"
        if len(cands) == 1:
            return self._constructor(cands[0]), "heuristic"
        return None, "ambiguous" if cands else "unresolved"
