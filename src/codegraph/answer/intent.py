"""Stage-1 intent routing: structural questions about a named symbol never need an LLM.

"Who calls `Client.send`?" is a graph query: exact, cited, free, milliseconds. Patterns only fire
when the target *looks like code* (backticks, dots, underscores, CamelCase or trailing `()`), and it
must resolve to a symbol; otherwise the question falls through to retrieval + synthesis. That
keeps "who uses cookies?" from being answered as "callers of the `cookies` property".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STRUCTURAL = ("callers", "callees", "impact", "definition")

_T = r"`?(?P<t>[A-Za-z_][\w.]*)(?P<paren>\(\))?`?"
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("callers", re.compile(rf"\b(?:who|what|which(?:\s+\w+)?)\s+(?:calls|invokes|uses)\s+{_T}", re.I)),
    ("callers", re.compile(rf"\b(?:callers|usages|call\s+sites|references)\s+(?:of|to)\s+{_T}", re.I)),
    ("callers", re.compile(rf"\bwhere\s+(?:is|are)\s+{_T}\s+(?:called|used|invoked|referenced)\b", re.I)),
    ("callees", re.compile(rf"\bwhat\s+(?:does|do)\s+{_T}\s+call\b", re.I)),
    ("callees", re.compile(rf"\b(?:callees|dependencies)\s+of\s+{_T}", re.I)),
    ("impact", re.compile(
        rf"\b(?:what|which)\b.{{0,40}}\b(?:break|breaks|affected|impacted)\b.{{0,40}}?"
        rf"\b(?:change|changing|modify|modifying|rename|renaming|remove|removing|delete|deleting)\s+{_T}", re.I)),
    ("impact", re.compile(rf"\b(?:impact|blast\s+radius)\s+of\s+(?:changing\s+)?{_T}", re.I)),
    ("definition", re.compile(rf"\bwhere\s+(?:is|are)\s+{_T}\s+(?:defined|declared|implemented)\b", re.I)),
    ("definition", re.compile(rf"^\s*(?:find|show|locate|define)\s+{_T}\s*\??\s*$", re.I)),
]


@dataclass(frozen=True)
class Intent:
    kind: str  # callers | callees | impact | definition | explain
    target: str | None = None

    @property
    def structural(self) -> bool:
        return self.kind in STRUCTURAL


def looks_like_code(token: str, backticked: bool, paren: bool) -> bool:
    return (
        backticked
        or paren
        or "." in token
        or "_" in token
        or bool(re.search(r"[a-z][A-Z]|^[A-Z][a-z]+[A-Z]", token))  # camelCase / CamelCase compound
    )


def classify(question: str) -> Intent:
    for kind, pattern in _PATTERNS:
        m = pattern.search(question)
        if not m:
            continue
        token = m.group("t").rstrip(".")
        start = m.start("t")
        backticked = start > 0 and question[start - 1] == "`"
        if looks_like_code(token, backticked, bool(m.group("paren"))):
            return Intent(kind, token)
    return Intent("explain")
