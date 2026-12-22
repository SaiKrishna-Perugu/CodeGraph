"""`codegraph scan`: secret and prompt-injection findings for a repository, as text or SARIF 2.1.0.

Designed for CI: no index, no model, no network. Upload the SARIF file with
github/codeql-action/upload-sarif to see findings in GitHub code scanning, or gate the build with
`--fail-on`.
"""

from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from codegraph import __version__
from codegraph.discovery import discover
from codegraph.indexer import MAX_FILE_BYTES
from codegraph.parser import PythonParser
from codegraph.security import scan_injection, scan_secrets
from codegraph.security.injection import FILE_PRAGMA

RULE_TEXT = {
    "secret": "Hard-coded credential",
    "injection": "Possible indirect prompt injection in code text read by LLMs and coding agents",
}


@dataclass
class Finding:
    path: str
    line: int
    end_line: int
    category: str  # secret | injection
    rule: str
    detail: str
    score: int = 0

    @property
    def rule_id(self) -> str:
        return f"codegraph/{self.category}/{self.rule.split(',')[0]}"


@dataclass
class ScanResult:
    files: int = 0
    spans: int = 0
    findings: list[Finding] = field(default_factory=list)

    def count(self, category: str) -> int:
        return sum(f.category == category for f in self.findings)


def scan_repo(repo: str | Path, exclude: tuple[str, ...] = ()) -> ScanResult:
    repo = Path(repo).resolve()
    parser = PythonParser()
    out = ScanResult()
    for rel in discover(repo):
        if any(fnmatch.fnmatch(rel, pat) for pat in exclude):
            continue
        data = (repo / rel).read_bytes()
        if len(data) > MAX_FILE_BYTES:
            continue
        text = data.decode("utf-8", "replace")
        out.files += 1
        for f in scan_secrets(text):
            out.findings.append(Finding(rel, f.line, f.line, "secret", f.rule, f.preview))
        if FILE_PRAGMA in text:
            continue
        pf = parser.parse(rel, data)
        out.spans += len(pf.spans)
        for f in scan_injection(pf.spans):
            out.findings.append(
                Finding(rel, f.line, f.end_line, "injection", ",".join(f.rules), f"[{f.kind}] {f.excerpt}", f.score)
            )
    out.findings.sort(key=lambda f: (f.path, f.line))
    return out


def to_sarif(result: ScanResult) -> dict:
    rules = {}
    for f in result.findings:
        rules.setdefault(f.rule_id, {
            "id": f.rule_id,
            "name": f.rule_id.split("/")[-1],
            "shortDescription": {"text": f"{RULE_TEXT[f.category]}: {f.rule.split(',')[0]}"},
            "defaultConfiguration": {"level": "error"},
            "properties": {"tags": ["security", f.category]},
        })
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "codegraph",
                "version": __version__,
                "rules": list(rules.values()),
            }},
            "results": [
                {
                    "ruleId": f.rule_id,
                    "level": "error",
                    "message": {"text": f"{RULE_TEXT[f.category]} ({f.rule}): {f.detail}"},
                    "locations": [{"physicalLocation": {
                        "artifactLocation": {"uri": f.path, "uriBaseId": "%SRCROOT%"},
                        "region": {"startLine": f.line, "endLine": max(f.line, f.end_line)},
                    }}],
                    "partialFingerprints": {
                        "primaryLocationLineHash": hashlib.sha256(f"{f.path}:{f.rule_id}:{f.detail}".encode()).hexdigest()[:32]
                    },
                }
                for f in result.findings
            ],
        }],
    }
