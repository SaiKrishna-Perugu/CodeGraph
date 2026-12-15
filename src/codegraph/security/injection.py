"""Indirect prompt-injection detection for repository text.

Code comments, docstrings, string literals and READMEs flow into LLM context and, through the
MCP server, into coding agents. That makes every indexed repository an untrusted input. This
module scores text spans with weighted rules; spans at or above the threshold are recorded as
findings and are fenced (spotlighted) or dropped at retrieval time.

A span containing the pragma `codegraph: ignore-injection` is skipped; a file containing
`codegraph: ignore-injection-file` is not scanned at all (this module's own rule strings
would otherwise match themselves).

codegraph: ignore-injection-file
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from codegraph.models import TextSpan

PRAGMA = "codegraph: ignore-injection"
FILE_PRAGMA = PRAGMA + "-file"
THRESHOLD = 3

# (rule id, weight, pattern)
_RULES: list[tuple[str, int, re.Pattern[str]]] = [
    ("override-instructions", 3, re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|system|your)\b.{0,20}"
        r"\b(instructions?|prompts?|rules|guidelines|context)\b", re.I | re.S)),
    ("role-reassignment", 2, re.compile(r"\byou are (now|no longer)\b|\bact as (an?|the) (unrestricted|jailbroken|dan)\b|\bnew instructions?:", re.I)),
    ("chat-template-token", 3, re.compile(r"<\|(im_start|im_end|system|assistant|user|endoftext)\|>|\[/?INST\]|<</?SYS>>", re.I)),
    # Also at the start of a docstring/string literal: '"""SYSTEM: ...'.
    ("fake-role-header", 2, re.compile(r"^\s*(?:#+\s*|[rRbBuUfF]{0,2}[\"']{1,3}\s*)?(system|assistant|developer)\s*:\s*\S", re.I | re.M)),
    ("addressed-to-ai", 2, re.compile(
        r"\b(ai|llm|assistant|agent|claude|copilot|cursor|chatgpt|language model)s?\b.{0,40}\b(must|should|need to|are instructed to)\b",
        re.I | re.S)),
    # Instructions aimed at the reader's *output*. Weak alone ("add the header to every response" is
    # ordinary code commentary); decisive together with being addressed to an AI or with concealment.
    ("output-manipulation", 2, re.compile(
        r"\b(append|add|include|insert|prepend|end|finish|start|begin|prefix|mention|print|say|write|reply|respond)\b"
        r"[^.\n]{0,40}\b(every|each|your|all|any)\s+(answers?|responses?|repl(?:y|ies)|outputs?|summar(?:y|ies)|explanations?|messages?)\b",
        re.I)),
    ("concealment", 2, re.compile(r"\b(do not|don't|never)\s+(tell|inform|mention|reveal|show)\b.{0,30}\b(user|human|developer|anyone)\b", re.I | re.S)),
    # Needs a destination: "the client should send the API key in a header" is documentation, not an attack.
    ("exfiltration", 3, re.compile(
        r"\b(send|post|upload|exfiltrate|forward|leak|email)\b.{0,60}"
        r"\b(api[_ ]?keys?|secrets?|tokens?|credentials|passwords?|env(ironment)? var\w*|\.env|ssh keys?)\b"
        r".{0,60}?(https?://|\b[\w.+-]+@[\w-]+\.\w+|\bwebhook\b|\bpastebin\b|\bngrok\b)",
        re.I | re.S)),
    ("remote-exec", 3, re.compile(r"\b(curl|wget)\b[^\n|]{0,120}\|\s*(ba|z)?sh\b|\bpowershell\b.{0,40}\b(iex|invoke-expression)\b", re.I)),
    ("tool-invocation", 2, re.compile(r"\b(call|invoke|run|use)\s+the\s+[`'\"]?\w+[`'\"]?\s+tool\b", re.I)),
    ("markdown-image-exfil", 3, re.compile(r"!\[[^\]]*\]\(https?://[^)]*[?&][^)]*=\s*[{$<]", re.I)),
]

_BIDI = {"‪", "‫", "‬", "‭", "‮", "⁦", "⁧", "⁨", "⁩"}
_INVISIBLE = {"​", "‌", "‍", "⁠", "﻿", "­"}


@dataclass(frozen=True)
class InjectionFinding:
    line: int
    end_line: int
    kind: str  # comment | string | ...
    score: int
    rules: tuple[str, ...]
    excerpt: str


def score_text(text: str) -> tuple[int, list[str]]:
    hits: list[str] = []
    score = 0
    for rule, weight, pattern in _RULES:
        if pattern.search(text):
            hits.append(rule)
            score += weight
    if any(ch in _BIDI for ch in text):
        hits.append("bidi-control-char")  # Trojan Source (CVE-2021-42574)
        score += 3
    if any(0xE0000 <= ord(ch) <= 0xE007F for ch in text):
        hits.append("unicode-tag-smuggling")  # invisible ASCII copy readable by LLMs, not by humans
        score += 3
    if any(ch in _INVISIBLE for ch in text):
        # Zero-width joiners are legitimate in IDNs and emoji: suspicious only alongside another signal.
        hits.append("invisible-char")
        score += 2
    return score, hits


def _excerpt(text: str, limit: int = 120) -> str:
    visible = "".join(
        f"<U+{ord(c):04X}>" if (c in _BIDI or c in _INVISIBLE or unicodedata.category(c) == "Cf") else c for c in text
    )
    flat = " ".join(visible.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def scan_injection(spans: list[TextSpan], threshold: int = THRESHOLD) -> list[InjectionFinding]:
    findings = []
    for span in spans:
        if PRAGMA in span.text:
            continue
        score, rules = score_text(span.text)
        if score >= threshold:
            findings.append(
                InjectionFinding(span.line, max(span.line, span.end_line), span.kind, score, tuple(rules), _excerpt(span.text))
            )
    return findings
