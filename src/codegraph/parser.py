"""Tree-sitter extraction of symbols, call sites, imports and scannable text from Python files.

The parser is purely syntactic: it never imports or executes repository code.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from codegraph.models import CallSite, ParsedFile, Symbol, TextSpan

_PY = Language(tspython.language())
_DOTTED = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_STRING_PREFIX = re.compile(r"^[rRbBuUfF]*")
_MAX_SIGNATURE = 300
_MAX_DOCSTRING = 2000
_MIN_SCANNED_STRING = 16
_PROPERTY = re.compile(r"^@\s*(?:(?:functools\.)?cached_property|property|\w+\.(getter|setter|deleter))\s*$")
_COMPARE = {"==": "__eq__", "!=": "__ne__", "<": "__lt__", "<=": "__le__", ">": "__gt__", ">=": "__ge__"}
_BINARY = {
    "+": "__add__", "-": "__sub__", "*": "__mul__", "/": "__truediv__", "//": "__floordiv__", "%": "__mod__",
    "@": "__matmul__", "|": "__or__", "&": "__and__", "^": "__xor__",
}
# Builtins that only forward to a method of their first argument.
_BUILTIN_PROTOCOL = {
    "len": "__len__", "bool": "__bool__", "str": "__str__", "repr": "__repr__", "hash": "__hash__", "iter": "__iter__",
    "next": "__next__", "list": "__iter__", "tuple": "__iter__", "set": "__iter__", "sorted": "__iter__",
}


def module_name(rel_path: str) -> tuple[str, bool]:
    """Map 'pkg/sub/mod.py' -> ('pkg.sub.mod', False); 'pkg/__init__.py' -> ('pkg', True).

    A leading 'src/' directory (src layout) is dropped so module names match import paths.
    """
    parts = list(PurePosixPath(rel_path).with_suffix("").parts)
    if len(parts) > 1 and parts[0] == "src":
        parts = parts[1:]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    return ".".join(parts) or "__root__", is_package


def resolve_relative(module: str, is_package: bool, level: int, name: str) -> str:
    """Resolve `from <level dots><name> import ...` against the importing module."""
    package = module.split(".") if is_package else module.split(".")[:-1]
    if level > 1:
        package = package[: len(package) - (level - 1)] if level - 1 <= len(package) else []
    base = ".".join(package)
    if name:
        return f"{base}.{name}" if base else name
    return base


class PythonParser:
    def __init__(self) -> None:
        self._parser = Parser(_PY)

    def parse(self, rel_path: str, source: bytes) -> ParsedFile:
        module, is_package = module_name(rel_path)
        tree = self._parser.parse(source)
        root = tree.root_node
        out = ParsedFile(path=rel_path, module=module, is_package=is_package)
        text = _Text(source)

        out.symbols.append(
            Symbol(
                qname=module,
                name=module.rsplit(".", 1)[-1],
                kind="module",
                path=rel_path,
                start_line=1,
                end_line=max(1, root.end_point.row + 1),
                docstring=_docstring(root, text),
                doc_lines=_doc_lines(root),
            )
        )

        # Explicit stack instead of recursion: deeply nested expressions must not hit the recursion limit.
        # Each entry: (node, scope qname, scope kind, enclosing class qname or None)
        stack: list[tuple[Node, str, str, str | None]] = [(root, module, "module", None)]
        implicit: list[tuple[CallSite, str | None]] = []
        while stack:
            node, scope, scope_kind, cls = stack.pop()
            t = node.type

            if t in ("function_definition", "class_definition"):
                name_node = node.child_by_field_name("name")
                body = node.child_by_field_name("body")
                if name_node is None or body is None:
                    continue
                name = text(name_node)
                qname = f"{scope}.{name}"
                if t == "function_definition":
                    kind = "method" if scope_kind == "class" else "function"
                    accessor = _accessor(node, text) if kind == "method" else None
                    params = node.child_by_field_name("parameters")
                    ret = node.child_by_field_name("return_type")
                    sig = f"def {name}{_squash(text(params)) if params else '()'}"
                    if ret is not None:
                        sig += f" -> {_squash(text(ret))}"
                        returns = simple_type(text(ret))
                        _note_type(out, qname, "->", returns)
                        if accessor == "get":
                            _note_type(out, scope, name, returns)
                    new_cls = cls
                    for p in params.named_children if params is not None else ():
                        if p.type in ("typed_parameter", "typed_default_parameter"):
                            pname = p.child_by_field_name("name") or (p.named_children[0] if p.named_children else None)
                            ptype = p.child_by_field_name("type")
                            if pname is not None and pname.type == "identifier" and ptype is not None:
                                _note_type(out, qname, text(pname), simple_type(text(ptype)))
                        elif p.type in ("identifier", "default_parameter"):  # hides an outer variable of that name
                            _note_type(out, qname, text(p.child_by_field_name("name") or p), "")
                else:
                    kind = "class"
                    accessor = None
                    supers = node.child_by_field_name("superclasses")
                    bases = []
                    if supers is not None:
                        for child in supers.named_children:
                            if child.type in ("identifier", "attribute") and _DOTTED.match(text(child)):
                                bases.append(text(child))
                    out.bases[qname] = bases
                    sig = f"class {name}({', '.join(bases)})" if bases else f"class {name}"
                    new_cls = qname
                out.symbols.append(
                    Symbol(
                        qname=qname,
                        name=name,
                        kind=kind,
                        path=rel_path,
                        start_line=node.start_point.row + 1,
                        end_line=node.end_point.row + 1,
                        signature=sig[:_MAX_SIGNATURE],
                        docstring=_docstring(body, text),
                        doc_lines=_doc_lines(body),
                        parent=scope,
                        is_property=accessor is not None,
                    )
                )
                # Parameters, return annotations and base classes evaluate in the *outer* scope; comments
                # between the header and the body are attached to the definition node, not the body.
                for child in reversed(node.children):
                    if child.id == body.id:
                        stack.append((body, qname, "class" if kind == "class" else "function", new_cls))
                    elif child.id != name_node.id:
                        stack.append((child, scope, scope_kind, cls))
                continue

            for receiver, method in _implicit_calls(node, text):
                hint = _value_hint(receiver, text)
                if hint:
                    implicit.append((CallSite(src=scope, expr=f"%{hint}.{method}", line=node.start_point.row + 1), cls))

            if t == "call":
                fn = node.child_by_field_name("function")
                if fn is not None:
                    expr = _callee_expr(fn, text)
                    if expr:
                        out.calls.append(CallSite(src=scope, expr=expr, line=node.start_point.row + 1))

            elif t == "assignment":
                # `x = Foo(...)` / `x: Foo = ...` -> local type hint for resolving `x.method()` later
                left, right, annot = (node.child_by_field_name(f) for f in ("left", "right", "type"))
                if left is not None and left.type == "identifier":
                    hint = simple_type(text(annot)) if annot is not None else _value_hint(right, text)
                    _note_type(out, scope, text(left), hint)
                elif left is not None and left.type == "attribute" and cls and scope_kind == "function":
                    # `self.x = Foo()` / `self.x: Foo = ...` / `self.x = param` -> attribute type of the class
                    target = text(left)
                    if target.startswith("self.") and target.count(".") == 1 and (right is None or right.type != "none"):
                        hint = simple_type(text(annot)) if annot is not None else _value_hint(right, text)
                        if hint.startswith("=") and "." not in hint:  # a local name: only its own type travels
                            hint = out.var_types.get((scope, hint[1:]), "")
                        _note_type(out, cls, target[5:], hint)

            elif t in ("for_statement", "for_in_clause"):
                left = node.child_by_field_name("left")
                for name_node in [left, *left.named_children] if left is not None else ():
                    if name_node.type == "identifier":
                        _note_type(out, scope, text(name_node), "")

            elif t == "as_pattern":
                # `with Foo() as x:`
                alias = node.child_by_field_name("alias")
                value = node.named_children[0] if node.named_children else None
                if alias is not None and alias.named_children and alias.named_children[0].type == "identifier":
                    _note_type(out, scope, text(alias.named_children[0]), _value_hint(value, text))

            elif t == "import_statement":
                for item in node.children_by_field_name("name"):
                    if item.type == "aliased_import":
                        target = text(item.child_by_field_name("name"))
                        out.imports[text(item.child_by_field_name("alias"))] = target
                    else:
                        dotted = text(item)
                        head = dotted.split(".", 1)[0]
                        out.imports.setdefault(head, head)
                continue

            elif t == "import_from_statement":
                self._from_import(node, text, out)
                continue

            elif t == "comment":
                out.spans.append(TextSpan("comment", node.start_point.row + 1, text(node), node.end_point.row + 1))
                continue

            elif t == "string":
                raw = text(node)
                if len(raw) >= _MIN_SCANNED_STRING:
                    out.spans.append(TextSpan("string", node.start_point.row + 1, raw, node.end_point.row + 1))
                continue

            # Push children in reverse so traversal order matches source order.
            for child in reversed(node.children):
                stack.append((child, scope, scope_kind, cls))

        # Implicit calls are resolved from the receiver's type only, so a receiver without one is not worth storing.
        out.calls += dict.fromkeys(site for site, owner in implicit if _typed(site, owner, module, out.var_types))
        out.symbols.sort(key=lambda s: (s.start_line, s.qname))
        out.calls.sort(key=lambda c: (c.line, c.expr))
        return out

    @staticmethod
    def _from_import(node: Node, text: "_Text", out: ParsedFile) -> None:
        mod_node = node.child_by_field_name("module_name")
        if mod_node is None:
            return
        if mod_node.type == "relative_import":
            raw = text(mod_node)
            level = len(raw) - len(raw.lstrip("."))
            base = resolve_relative(out.module, out.is_package, level, raw.lstrip("."))
        else:
            base = text(mod_node)
        if any(c.type == "wildcard_import" for c in node.children):
            out.imports[f"*{base}"] = base  # star import: resolver searches this module for unbound names
        for item in node.children_by_field_name("name"):
            if item.type == "aliased_import":
                name = text(item.child_by_field_name("name"))
                binding = text(item.child_by_field_name("alias"))
            else:
                name = binding = text(item)
            out.imports[binding] = f"{base}.{name}" if base else name


class _Text:
    """Slice node text from the original bytes (robust across tree-sitter versions)."""

    def __init__(self, source: bytes) -> None:
        self._src = source

    def __call__(self, node: Node | None) -> str:
        if node is None:
            return ""
        return self._src[node.start_byte : node.end_byte].decode("utf-8", "replace")


_LITERALS = {
    "string", "concatenated_string", "integer", "float", "list", "dictionary", "set", "tuple",
    "list_comprehension", "dictionary_comprehension", "set_comprehension", "true", "false", "none",
}
_TYPING_WRAPPERS = {"Optional", "Union", "None", "typing", "t"}
_CONTAINERS = {
    "list", "dict", "set", "tuple", "frozenset", "type", "List", "Dict", "Set", "Tuple", "Type", "FrozenSet",
    "Sequence", "Mapping", "MutableMapping", "Iterable", "Iterator", "Callable", "Awaitable", "Coroutine",
    "Generator", "AsyncIterator", "AsyncGenerator", "AsyncIterable", "Collection", "ClassVar", "Literal",
}
_ANNOTATED = re.compile(r"^\s*(?:typing\.)?Annotated\[\s*([^,\]]+)")


def simple_type(annotation: str) -> str:
    """Reduce an annotation to one class expression, or '' if it isn't a single plain class.

    'httpx.Client' -> 'httpx.Client'; 'Optional[Client]' / 'Client | None' / '"Client"' -> 'Client';
    'Annotated[Session, Depends(db)]' -> 'Session'; 'list[Client]' / 'A | B' -> ''.
    """
    s = annotation.strip().strip("'\"")
    m = _ANNOTATED.match(s)
    if m:
        return simple_type(m.group(1))
    names = re.findall(r"[A-Za-z_][\w.]*", s)
    if any(n.rsplit(".", 1)[-1] in _CONTAINERS for n in names):
        return ""
    kept = {n for n in names if n.rsplit(".", 1)[-1] not in _TYPING_WRAPPERS}
    return kept.pop() if len(kept) == 1 else ""


def _accessor(node: Node, text: _Text) -> str | None:
    """'get' for a property getter, 'other' for its setter or deleter, None for a normal method."""
    if node.parent is not None and node.parent.type == "decorated_definition":
        for child in node.parent.children:
            m = _PROPERTY.match(text(child)) if child.type == "decorator" else None
            if m:
                return "other" if m.group(1) in ("setter", "deleter") else "get"
    return None


def _implicit_calls(node: Node, text: _Text):
    """(receiver, method) pairs that Python runs for syntax other than a call: `with x`, `x[k]`, `k in x`, `x.prop`…"""
    t = node.type
    field = node.child_by_field_name
    parent = node.parent
    if t == "attribute":
        if parent is None or parent.type != "call" or parent.child_by_field_name("function").id != node.id:
            yield field("object"), text(field("attribute"))
    elif t == "subscript":
        method = "__getitem__"
        if parent is not None and parent.type == "delete_statement":
            method = "__delitem__"
        elif parent is not None and parent.type == "assignment" and parent.child_by_field_name("left").id == node.id:
            method = "__setitem__"
        yield field("value"), method
    elif t == "with_item":
        value = field("value")
        if value is not None and value.type == "as_pattern":
            value = value.named_children[0]
        statement = parent.parent if parent is not None and parent.type == "with_clause" else parent
        prefix = "a" if statement is not None and statement.children[0].type == "async" else ""
        yield value, f"__{prefix}enter__"
        yield value, f"__{prefix}exit__"
    elif t in ("for_statement", "for_in_clause"):
        yield field("right"), "__aiter__" if node.children[0].type == "async" else "__iter__"
    elif t == "comparison_operator" and len(node.named_children) == 2:
        left, right = node.named_children
        op = " ".join(text(c) for c in node.children if c.id not in (left.id, right.id))
        if op in ("in", "not in"):
            yield right, "__contains__"
        elif op in _COMPARE:
            yield left, _COMPARE[op]
    elif t in ("binary_operator", "augmented_assignment"):
        op = text(field("operator"))
        if op.rstrip("=") in _BINARY:
            yield field("left"), _BINARY[op.rstrip("=")]
    elif t == "not_operator":
        yield field("argument"), "__bool__"
    elif t == "boolean_operator":
        yield field("left"), "__bool__"
    elif t in ("if_statement", "elif_clause", "while_statement"):
        yield field("condition"), "__bool__"
    elif t == "conditional_expression" and len(node.named_children) == 3:
        yield node.named_children[1], "__bool__"
    elif t == "call" and field("function").type == "identifier" and field("arguments") is not None:
        method, args = _BUILTIN_PROTOCOL.get(text(field("function"))), field("arguments").named_children
        if method and args:
            yield args[0], method


def _typed(site: CallSite, cls: str | None, module: str, var_types: dict[tuple[str, str], str]) -> bool:
    if not site.expr.startswith("%="):
        return True  # the receiver is a call: its class or return type decides
    head = site.expr[2:].split(".", 1)[0]
    if head in ("self", "cls"):
        return cls is not None
    scope = site.src
    while True:
        hint = var_types.get((scope, head))
        if hint is not None:
            return bool(hint)
        if scope == module or "." not in scope:
            return False
        scope = scope.rsplit(".", 1)[0]


def _value_hint(value: Node | None, text: _Text) -> str:
    while value is not None and value.type in ("await", "parenthesized_expression") and value.named_children:
        value = value.named_children[0]
    if value is not None and value.type in ("identifier", "attribute"):
        raw = "".join(text(value).split())
        return f"={raw}" if _DOTTED.match(raw) else ""
    return _constructor_hint(value, text)


def _constructor_hint(value: Node | None, text: _Text) -> str:
    if value is not None and value.type == "call":
        fn = value.child_by_field_name("function")
        if fn is not None and fn.type in ("identifier", "attribute"):
            raw = "".join(text(fn).split())
            if _DOTTED.match(raw):
                return raw  # the resolver finds the class, or the return type of the function
    return ""


def _note_type(out: ParsedFile, scope: str, var: str, hint: str) -> None:
    """First binding wins; a second, different binding in the same scope makes the type unknown."""
    if var in ("self", "cls"):
        return
    key = (scope, var)
    prev = out.var_types.get(key)
    if prev is None:
        out.var_types[key] = hint
    elif prev != hint:
        out.var_types[key] = ""


def _callee_expr(fn: Node, text: _Text) -> str | None:
    raw = "".join(text(fn).split())
    if fn.type in ("identifier", "attribute") and _DOTTED.match(raw):
        return raw
    if fn.type == "attribute":
        attr = fn.child_by_field_name("attribute")
        obj = fn.child_by_field_name("object")
        if attr is not None:
            if obj is not None and obj.type in _LITERALS:
                return f"!.{text(attr)}"  # method on a literal ("".join, [].append): always builtin
            return f"~.{text(attr)}"  # receiver is a call/subscript/etc: only the method name is known
    return None


def _doc_node(body: Node) -> Node | None:
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and child.named_children and child.named_children[0].type == "string":
            return child.named_children[0]
        return None
    return None


def _doc_lines(body: Node) -> tuple[int, int]:
    node = _doc_node(body)
    return (node.start_point.row + 1, node.end_point.row + 1) if node is not None else (0, 0)


def _docstring(body: Node, text: _Text) -> str:
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and child.named_children:
            first = child.named_children[0]
            if first.type == "string":
                return _strip_string(text(first))[:_MAX_DOCSTRING]
        return ""
    return ""


def _strip_string(raw: str) -> str:
    s = _STRING_PREFIX.sub("", raw.strip())
    for q in ('"""', "'''", '"', "'"):
        if s.startswith(q) and s.endswith(q) and len(s) >= 2 * len(q):
            return s[len(q) : -len(q)].strip()
    return s


def _squash(s: str) -> str:
    return " ".join(s.split())
