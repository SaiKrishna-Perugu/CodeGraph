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
    doc_lines: tuple[int, int] = (0, 0)  # 1-based line range of the docstring literal; (0, 0) = none


@dataclass(frozen=True)
class CallSite:
    src: str  # qname of the innermost enclosing symbol
    # callee expression: "helper", "self.save", "json.dumps",
    # "~.send" (receiver is an arbitrary expression), "!.join" (receiver is a literal)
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
    # (scope qname, variable) -> type expression from an annotation or `x = Foo()`; '' = unknown/conflicting
    var_types: dict[tuple[str, str], str] = field(default_factory=dict)
    spans: list[TextSpan] = field(default_factory=list)
