"""Plain data records shared by the parser, resolver, store and query layers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Symbol:
    qname: str  # fully qualified, e.g. "httpx._client.Client.send"
    name: str  # short name, e.g. "send"
    kind: str  # module | class | function | method
    path: str  # repo-relative POSIX path
    start_line: int  # 1-based, inclusive
    end_line: int
    signature: str = ""
    docstring: str = ""
    parent: str | None = None
    is_property: bool = False  # reading `obj.name` runs this method
    doc_lines: tuple[int, int] = (0, 0)  # 1-based line range of the docstring literal; (0, 0) = none


@dataclass(frozen=True)
class CallSite:
    src: str  # qname of the innermost enclosing symbol
    # callee expression: "helper", "self.save", "json.dumps",
    # "~.send" (receiver is an arbitrary expression), "!.join" (receiver is a literal),
    # "%=self.headers.__getitem__" (implicit: runs code without a call; the receiver is a type hint, see below)
    expr: str
    line: int

    @property
    def last_name(self) -> str:
        return self.expr.rsplit(".", 1)[-1]


@dataclass(frozen=True)
class TextSpan:
    """A comment / string literal handed to the security scanners."""

    kind: str  # comment | string
    line: int
    text: str
    end_line: int = 0  # 0 = same as line


@dataclass
class ParsedFile:
    path: str
    module: str
    is_package: bool
    symbols: list[Symbol] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    imports: dict[str, str] = field(default_factory=dict)  # local binding -> fully qualified target
    bases: dict[str, list[str]] = field(default_factory=dict)  # class qname -> base expressions
    # (scope qname, variable) -> type hint; '' = unknown/conflicting. A hint is an annotation or callee ("Foo",
    # "self.make") or, with a leading "=", a value whose type is meant ("=self.headers"). The scope is a function
    # or module for variables and a class for attributes; the variable "->" is a function's return type.
    var_types: dict[tuple[str, str], str] = field(default_factory=dict)
    spans: list[TextSpan] = field(default_factory=list)
