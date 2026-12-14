"""Secret scanning and redaction.

Runs before anything is persisted or sent to a model: secrets in docstrings, default arguments
or code bodies are replaced with a typed placeholder. Findings store a masked preview only.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

# (rule id, pattern, group holding the secret value)
_RULES: list[tuple[str, re.Pattern[str], int]] = [
    ("aws-access-key-id", re.compile(r"\b((?:AKIA|ASIA)[0-9A-Z]{16})\b"), 1),
    ("github-token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{36,255})\b"), 1),
    ("github-fine-grained-pat", re.compile(r"\b(github_pat_[A-Za-z0-9_]{60,255})\b"), 1),
    ("anthropic-api-key", re.compile(r"\b(sk-ant-[A-Za-z0-9_\-]{20,})"), 1),
    ("openai-api-key", re.compile(r"\b(sk-(?!ant-)(?:proj-)?[A-Za-z0-9_\-]{20,})"), 1),
    ("slack-token", re.compile(r"\b(xox[baprs]-[A-Za-z0-9\-]{10,})"), 1),
    ("google-api-key", re.compile(r"\b(AIza[0-9A-Za-z_\-]{35})\b"), 1),
    ("private-key", re.compile(r"(-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----)"), 1),
    (
        "generic-assignment",
        re.compile(
            r"""(?ix)\b[\w.]*(?:api[_-]?key|secret|passw(?:or)?d|token|auth[_-]?key|access[_-]?key)[\w]*
                \s*[:=]\s*[rbuf]?["']([^"'\s]{12,})["']"""
        ),
        1,
    ),
]
_GENERIC_MIN_ENTROPY = 3.2
_PLACEHOLDER_HINTS = ("example", "xxxx", "changeme", "your", "dummy", "placeholder", "<", "${", "{{", "test")


@dataclass(frozen=True)
class SecretFinding:
    rule: str
    line: int
    preview: str  # masked, never the full secret


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _is_real_secret(rule: str, value: str) -> bool:
    if rule != "generic-assignment":
        return True
    low = value.lower()
    if any(h in low for h in _PLACEHOLDER_HINTS):
        return False
    if value.startswith(("/", "./", "http://", "https://")) or value.count("/") >= 2:
        return False  # URL / path such as tokenUrl="/api/oauth/token"
    return shannon_entropy(value) >= _GENERIC_MIN_ENTROPY


def _mask(value: str) -> str:
    return value[:4] + f"...[{len(value)} chars]"


def _matches(text: str):
    for rule, pattern, group in _RULES:
        for m in pattern.finditer(text):
            value = m.group(group)
            if _is_real_secret(rule, value):
                yield rule, m.start(group), m.end(group), value


def scan_secrets(text: str) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    seen: set[tuple[int, int]] = set()
    for rule, start, end, value in _matches(text):
        if any(s <= start < e for s, e in seen):
            continue  # already reported by a more specific rule
        seen.add((start, end))
        findings.append(SecretFinding(rule, text.count("\n", 0, start) + 1, _mask(value)))
    return sorted(findings, key=lambda f: (f.line, f.rule))


def redact(text: str) -> str:
    """Replace every detected secret with [REDACTED:<rule>]."""
    order = {rule: i for i, (rule, _, _) in enumerate(_RULES)}
    spans = sorted({(s, e, r) for r, s, e, _ in _matches(text)}, key=lambda x: (x[0], -x[1], order[x[2]]))
    out, cursor = [], 0
    for start, end, rule in spans:
        if start < cursor:
            continue
        out.append(text[cursor:start])
        out.append(f"[REDACTED:{rule}]")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)
