"""Identifier-aware tokenization: `_send_handling_redirects` and `sendHandlingRedirects` both yield
'send', 'handling', 'redirect'. Shared by BM25 over symbol cards and over baseline chunks."""

from __future__ import annotations

import keyword
import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOPWORDS = frozenset(
    set(keyword.kwlist)
    | {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "i", "if",
        "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "should", "so", "that", "the", "their",
        "then", "there", "this", "to", "use", "used", "uses", "using", "was", "we", "what", "when", "where",
        "which", "who", "why", "will", "with", "you", "your", "e", "g", "self", "cls", "none", "true", "false",
        "get", "set", "code", "function", "method", "class", "def", "return", "returns",
    }
)


def _norm(tok: str) -> str:
    # Minimal plural folding, applied identically to documents and queries.
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for ident in _IDENT.findall(text):
        parts = [p.lower() for seg in ident.split("_") for p in _CAMEL.findall(seg)]
        whole = ident.strip("_").lower()
        if len(parts) > 1 and whole and whole not in STOPWORDS:
            out.append(whole)  # keep the compound too: exact identifier matches should outrank partial ones
        out.extend(_norm(p) for p in parts if len(p) > 1 and p not in STOPWORDS)
    return out
