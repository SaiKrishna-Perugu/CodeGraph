"""Symbol cards: the retrieval unit. One per symbol, aligned with what the graph can expand.

A card is built only from its own file (signature, docstring, call expressions, first body lines),
so it changes exactly when that file is re-parsed and incremental indexing stays exact.
Lines with prompt-injection findings are withheld *before* the card is stored or embedded.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from codegraph.models import ParsedFile, Symbol
from codegraph.security import redact

BODY_LINES = 40
MAX_CARD_CHARS = 2500
MAX_CALLS = 25


def withheld_marker(path: str, line: int) -> str:
    return f"[withheld: possible prompt injection at {path}:{line}]"


def apply_withholding(lines: list[str], ranges: list[tuple[int, int]], path: str, first_line: int = 1) -> list[str]:
    """Replace 1-based line ranges with a marker (once per range). `lines[0]` is line `first_line`."""
    out = list(lines)
    for start, end in ranges:
        for n in range(max(start, first_line), min(end, first_line + len(out) - 1) + 1):
            out[n - first_line] = withheld_marker(path, start) if n == max(start, first_line) else ""
    return out


@dataclass(frozen=True)
class Card:
    qname: str
    path: str
    kind: str
    start_line: int
    head: str  # "method httpx._client.Client.send\ndef send(self, request, ...)"
    doc: str
    body: str  # "calls: ...\n" + leading source lines

    @property
    def text(self) -> str:
        return card_text(self.head, self.doc, self.body)

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def card_text(head: str, doc: str, body: str) -> str:
    return "\n".join(p for p in (head, doc, body) if p)[:MAX_CARD_CHARS]


def build_cards(
    pf: ParsedFile, symbols: list[Symbol], lines: list[str], withheld: list[tuple[int, int]]
) -> list[tuple[str, str, str, int, str, str, str, str]]:
    calls_by_src: dict[str, list[str]] = {}
    for c in pf.calls:
        expr = c.expr[2:] if c.expr.startswith(("~.", "!.")) else c.expr
        bucket = calls_by_src.setdefault(c.src, [])
        if expr not in bucket and len(bucket) < MAX_CALLS:
            bucket.append(expr)
    children: dict[str, list[str]] = {}
    for s in symbols:
        if s.parent:
            children.setdefault(s.parent, []).append(s.name)
    safe = apply_withholding(lines, withheld, pf.path)

    rows = []
    for s in symbols:
        head = f"{s.kind} {s.qname}" + (f"\n{s.signature}" if s.signature else "")
        doc = _withhold_doc(s, withheld, pf.path)
        calls = calls_by_src.get(s.qname, [])
        parts = [f"calls: {', '.join(calls)}"] if calls else []
        if s.kind == "module":
            if children.get(s.qname):
                parts.append(f"defines: {', '.join(children[s.qname][:60])}")
        else:
            if s.kind == "class" and children.get(s.qname):
                parts.append(f"members: {', '.join(children[s.qname][:40])}")
            end = min(s.end_line, s.start_line + BODY_LINES - 1)
            parts.append("\n".join(safe[s.start_line - 1 : end]))
        body = redact("\n".join(parts))
        card = Card(s.qname, s.path, s.kind, s.start_line, head, doc, body)
        rows.append((card.qname, card.path, card.kind, card.start_line, card.head, card.doc, card.body, card.sha))
    return rows


def withhold_docstring(s: Symbol, withheld: list[tuple[int, int]], path: str) -> str:
    """If any injection finding overlaps the docstring literal (exact line range from the parser), the
    whole docstring is withheld. v1 guessed "within 6 lines of def", which multi-line signatures defeat."""
    if not s.docstring or not withheld:
        return s.docstring
    a, b = s.doc_lines if s.doc_lines != (0, 0) else (s.start_line, s.start_line + s.docstring.count("\n") + 6)
    for start, end in withheld:
        if start <= b and end >= a:
            return withheld_marker(path, start)
    return s.docstring


_withhold_doc = withhold_docstring
