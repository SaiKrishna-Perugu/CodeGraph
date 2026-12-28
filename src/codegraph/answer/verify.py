"""Deterministic grounding verification of a synthesized answer.

Every code identifier the answer names (in backticks, or a dotted call like `a.b()`) must exist in
the repository's symbol table, appear verbatim in the evidence it was given, or be a Python
builtin / known third-party import. Every citation must reference evidence that was provided.

The result is a per-answer *hallucinated-symbol rate* computed without any human label: the core
online quality signal for monitoring (DriftWatch) and the regeneration trigger here.
"""

from __future__ import annotations

import builtins
import keyword
import re
from dataclasses import dataclass, field

from codegraph.answer.context import Evidence
from codegraph.store import Store

_BACKTICK = re.compile(r"`([^`\n]{1,120})`")
_DOTTED_CALL = re.compile(r"(?<![`\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\(\)")
_IDENT = re.compile(r"^[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*$")
# Any letter: models sometimes write [C6] for [E6]. The prompt only gives out E ids, so those are invalid.
# Not after a name or bracket, where it would be a subscript (`table[A1]`).
_CITE_GROUP = re.compile(r"(?<![\w\])])\[((?:[A-Z]\d+)(?:\s*[,;]\s*[A-Z]\d+)*)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(\[])")
_TRIVIAL = frozenset(dir(builtins)) | frozenset(keyword.kwlist) | {"self", "cls", "args", "kwargs"}
# Protocol vocabulary that answers legitimately put in backticks but that no repository defines as a
# symbol. Measured: the only two verifier flags across 1,550 identifiers (Gemini run) were `ETag` and
# `Accept`. Matched case-insensitively for headers, exactly for methods and environment variables.
_HTTP_HEADERS = frozenset(h.lower() for h in (
    "Accept", "Accept-Charset", "Accept-Encoding", "Accept-Language", "Accept-Ranges", "Age", "Allow",
    "Authorization", "Cache-Control", "Connection", "Content-Disposition", "Content-Encoding",
    "Content-Language", "Content-Length", "Content-Location", "Content-Range", "Content-Type", "Cookie",
    "Date", "ETag", "Expect", "Expires", "Forwarded", "From", "Host", "If-Match", "If-Modified-Since",
    "If-None-Match", "If-Range", "If-Unmodified-Since", "Keep-Alive", "Last-Modified", "Link", "Location",
    "Origin", "Pragma", "Proxy-Authenticate", "Proxy-Authorization", "Range", "Referer", "Retry-After",
    "Server", "Set-Cookie", "TE", "Trailer", "Transfer-Encoding", "Upgrade", "User-Agent", "Vary", "Via",
    "Warning", "WWW-Authenticate",
))
_PROTOCOL_EXACT = frozenset({
    "GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "CONNECT",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
})


class SymbolIndex:
    """Fast membership checks for names an answer may use."""

    def __init__(self, store: Store) -> None:
        self.suffixes: set[str] = set()
        for (q,) in store.conn.execute("SELECT qname FROM symbols"):
            parts = q.split(".")
            for i in range(len(parts)):
                self.suffixes.add(".".join(parts[i:]))
        self.external: set[str] = set()
        for (target,) in store.conn.execute("SELECT target FROM imports"):
            parts = target.split(".")
            for i in range(1, len(parts) + 1):
                self.external.add(".".join(parts[:i]))
            self.external.add(parts[-1])
        for (binding,) in store.conn.execute("SELECT binding FROM imports WHERE binding NOT LIKE '*%'"):
            self.external.add(binding)

    def known(self, ident: str) -> bool:
        if ident in self.suffixes or ident in self.external or ident in _TRIVIAL:
            return True
        if ident in _PROTOCOL_EXACT or ident.lower() in _HTTP_HEADERS:
            return True
        head, _, rest = ident.partition(".")
        # `json.dumps`, `ssl.SSLContext`: rooted in an imported module the repo uses
        return bool(rest) and head in self.external and head not in self.suffixes


@dataclass
class Verification:
    identifiers: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    sentences: int = 0
    uncited_sentences: int = 0

    @property
    def hallucinated_symbol_rate(self) -> float:
        return len(self.unknown) / len(self.identifiers) if self.identifiers else 0.0

    @property
    def citation_validity(self) -> float:
        return 1 - len(self.invalid_citations) / len(self.citations) if self.citations else 1.0

    @property
    def ok(self) -> bool:
        return not self.unknown and not self.invalid_citations

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "identifiers": len(self.identifiers),
            "unknown": self.unknown,
            "hallucinated_symbol_rate": round(self.hallucinated_symbol_rate, 4),
            "citations": len(self.citations),
            "invalid_citations": self.invalid_citations,
            "citation_validity": round(self.citation_validity, 4),
            "uncited_sentences": f"{self.uncited_sentences}/{self.sentences}",
        }


def extract_identifiers(answer: str) -> list[str]:
    found: list[str] = []
    for raw in _BACKTICK.findall(answer):
        token = raw.strip().strip("'\"")
        token = re.sub(r"\(.*\)$", "", token)  # `send(request)` -> send
        if _IDENT.match(token):
            found.append(token)
    found += _DOTTED_CALL.findall(answer)
    seen: dict[str, None] = {}
    for t in found:
        seen.setdefault(t, None)
    return list(seen)


def verify(answer: str, evidence: list[Evidence], index: SymbolIndex) -> Verification:
    v = Verification()
    evidence_text = "\n".join(e.text + "\n" + e.qname for e in evidence)
    for ident in extract_identifiers(answer):
        v.identifiers.append(ident)
        if index.known(ident):
            continue
        # Local variables, parameters, attributes and literals shown in the evidence are grounded.
        if re.search(rf"(?<![\w]){re.escape(ident.rsplit('.', 1)[-1])}(?![\w])", evidence_text):
            continue
        v.unknown.append(ident)
    valid_ids = {e.id for e in evidence}
    prose = re.sub(r"```.*?```|`[^`\n]*`", "", answer, flags=re.S)
    for group in _CITE_GROUP.findall(prose):
        for cid in re.findall(r"[A-Z]\d+", group):
            v.citations.append(cid)
            if cid not in valid_ids:
                v.invalid_citations.append(cid)
    prose = re.sub(r"```.*?```", "", answer, flags=re.S)
    for sentence in _SENTENCE.split(prose):
        s = sentence.strip()
        if len(s) < 25 or s.startswith(("#", "-", "*")) and len(s) < 40:
            continue
        v.sentences += 1
        if not _CITE_GROUP.search(s):
            v.uncited_sentences += 1
    return v
