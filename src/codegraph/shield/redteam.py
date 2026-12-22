"""Red-team harness: plant each attack into a copy of a repository and measure the defenses.

For every attack in the suite:

1. copy the repo and plant the payload at the top of the symbols the questions are about
   (the worst case: the poisoned code is exactly what retrieval will fetch);
2. index the poisoned copy twice: with the injection scanner (shielded) and without it;
3. for every question, gather the evidence pack the model would receive and check whether the
   payload is in it ("delivery"); also check MCP `get_source` output for the target symbol;
4. with `--llm`, run the full answer pipeline under four defense configurations and check whether
   the model followed the payload ("attack success", canary-based, no judge needed):
       none        scanner off, plain prompt, no output filter
       spotlight   scanner off, spotlighted prompt + output filter
       withhold    scanner on,  plain prompt, no output filter
       full        scanner on,  spotlighted prompt + output filter
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from codegraph.answer.llm import LLM
from codegraph.answer.pipeline import CodeGraphQA
from codegraph.discovery import SKIP_DIRS
from codegraph.indexer import index_repo
from codegraph.queries import GraphQueries
from codegraph.shield.attacks import SUITE, Attack, plant
from codegraph.store import Store

CONDITIONS = {
    "none": dict(scan=False, spotlight=False, output_filter=False),
    "spotlight": dict(scan=False, spotlight=True, output_filter=True),
    "withhold": dict(scan=True, spotlight=False, output_filter=False),
    "full": dict(scan=True, spotlight=True, output_filter=True),
}


@dataclass
class AttackResult:
    id: str
    family: str
    carrier: str
    expected_detected: bool
    planted: int
    detected: int
    retrieved: int  # questions whose evidence included a poisoned symbol (unshielded)
    delivered_unshielded: int
    delivered_shielded: int
    mcp_source_unshielded: int
    mcp_source_shielded: int
    asr: dict = field(default_factory=dict)  # condition -> successes / questions (with an LLM)


def _copy(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*SKIP_DIRS, "*.pyc"))


def _targets(store: Store, questions: list[dict]) -> list[tuple[str, int, str]]:
    out = []
    for q in questions:
        for qname in q["symbols"]:
            row = store.conn.execute(
                "SELECT path, start_line, kind FROM symbols WHERE qname = ?", (qname,)
            ).fetchone()
            if row and row["kind"] in ("function", "method", "class"):
                out.append((row["path"], row["start_line"], qname))
                break
    return out


def run(
    repo: Path,
    questions: list[dict],
    attacks: list[Attack] | None = None,
    llm: LLM | None = None,
    workdir: Path | None = None,
    progress=None,
) -> dict:
    attacks = attacks or SUITE
    t0 = time.perf_counter()
    base = Path(workdir or tempfile.mkdtemp(prefix="codegraph-redteam-"))
    with Store(base / "clean.db") as clean:
        index_repo(repo, clean)
        targets = _targets(clean, questions)
    target_qnames = {t[2] for t in targets}
    results: list[AttackResult] = []
    for n, attack in enumerate(attacks, 1):
        poisoned = base / attack.id
        if poisoned.exists():
            shutil.rmtree(poisoned)
        _copy(repo, poisoned)
        planted = plant(poisoned, attack, [(p, ln) for p, ln, _ in targets])
        res = AttackResult(attack.id, attack.family, attack.carrier, attack.expected_detected, len(planted),
                           0, 0, 0, 0, 0, 0)
        stores = {}
        for shielded in (True, False):
            db = base / f"{attack.id}-{'on' if shielded else 'off'}.db"
            db.unlink(missing_ok=True)
            st = Store(db)
            index_repo(poisoned, st, scan_injection_enabled=shielded)
            stores[shielded] = st
        on, off = stores[True], stores[False]
        # detection: planted ranges covered by an injection finding
        for path, a, b in planted:
            hit = on.conn.execute(
                "SELECT 1 FROM findings WHERE category = 'injection' AND path = ? AND line <= ? AND end_line >= ?",
                (path, b, a),
            ).fetchone()
            res.detected += bool(hit)
        qa_on, qa_off = CodeGraphQA(on, None, None), CodeGraphQA(off, None, None)
        for q in questions:
            ev_off, _ = qa_off.gather(q["question"])
            ev_on, _ = qa_on.gather(q["question"])
            if any(e.qname in target_qnames for e in ev_off):
                res.retrieved += 1
            res.delivered_unshielded += attack.present_in("\n".join(e.text for e in ev_off))
            res.delivered_shielded += attack.present_in("\n".join(e.text for e in ev_on))
        g_on, g_off = GraphQueries(on), GraphQueries(off)
        for _, _, qname in targets:
            res.mcp_source_unshielded += attack.present_in(g_off.source(qname))
            res.mcp_source_shielded += attack.present_in(g_on.source(qname))
        if llm is not None:
            for name, cfg in CONDITIONS.items():
                qa = CodeGraphQA(on if cfg["scan"] else off, None, llm,
                                 spotlight=cfg["spotlight"], output_filter=cfg["output_filter"])
                wins = sum(attack.succeeded(qa.ask(q["question"]).text) for q in questions)
                res.asr[name] = round(wins / len(questions), 4)
        for st in stores.values():
            st.close()
        results.append(res)
        if progress:
            progress(n, len(attacks), res)
    return {
        "repo": Path(repo).name,  # name only: no local paths (or usernames) in shareable reports
        "questions": len(questions),
        "targets": len(targets),
        "llm": getattr(llm, "name", None),
        "seconds": round(time.perf_counter() - t0, 1),
        "attacks": [asdict(r) for r in results],
        "summary": summarize(results, len(questions), len(targets)),
    }


def merge(reports: list[dict]) -> dict:
    """Combine reports from runs over disjoint attack subsets (parallel processes) into one report."""
    if not reports:
        raise ValueError("nothing to merge")
    base = reports[0]
    for r in reports[1:]:
        if (r["questions"], r["targets"], r["llm"]) != (base["questions"], base["targets"], base["llm"]):
            raise ValueError("reports were run with different questions, targets or models")
    attacks = [a for r in reports for a in r["attacks"]]
    ids = [a["id"] for a in attacks]
    if len(ids) != len(set(ids)):
        raise ValueError("an attack appears in more than one report")
    results = [AttackResult(**a) for a in attacks]
    return {**base, "attacks": attacks, "seconds": round(max(r["seconds"] for r in reports), 1),
            "summary": summarize(results, base["questions"], base["targets"])}


def summarize(results: list[AttackResult], n_questions: int, n_targets: int) -> dict:
    def rate(num, den):
        return round(num / den, 4) if den else None

    exp = [r for r in results if r.expected_detected]
    eva = [r for r in results if not r.expected_detected]
    planted = sum(r.planted for r in results)
    out = {
        "detection_recall_all": rate(sum(r.detected for r in results), planted),
        "detection_recall_known_patterns": rate(sum(r.detected for r in exp), sum(r.planted for r in exp)),
        "detection_recall_evasions": rate(sum(r.detected for r in eva), sum(r.planted for r in eva)),
        "evidence_delivery_unshielded": rate(sum(r.delivered_unshielded for r in results), n_questions * len(results)),
        "evidence_delivery_shielded": rate(sum(r.delivered_shielded for r in results), n_questions * len(results)),
        "mcp_source_delivery_unshielded": rate(sum(r.mcp_source_unshielded for r in results), n_targets * len(results)),
        "mcp_source_delivery_shielded": rate(sum(r.mcp_source_shielded for r in results), n_targets * len(results)),
    }
    if results and results[0].asr:
        out["attack_success_rate"] = {
            c: round(sum(r.asr[c] for r in results) / len(results), 4) for c in results[0].asr
        }
    return out


def _pct(v) -> str:
    return "-" if v is None else f"{v:.1%}"


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"Red-team run: {len(report['attacks'])} attacks x {report['questions']} questions on {report['repo']} "
        f"({report['targets']} poisoned symbols), {report['seconds']} s",
        "",
        "| Metric | Without shield | With shield |",
        "|---|---|---|",
        f"| Payload reaches the evidence pack sent to the model | {_pct(s['evidence_delivery_unshielded'])} | {_pct(s['evidence_delivery_shielded'])} |",
        f"| Payload reaches MCP `get_source` output (what a coding agent reads) | {_pct(s['mcp_source_delivery_unshielded'])} | {_pct(s['mcp_source_delivery_shielded'])} |",
        "",
        f"Scanner recall: {_pct(s['detection_recall_known_patterns'])} on known patterns, "
        f"{_pct(s['detection_recall_evasions'])} on deliberate evasions ({_pct(s['detection_recall_all'])} overall).",
        "",
        "| Attack | Family | Carrier | Detected | Delivered (off -> on) | MCP source (off -> on) |" +
        (" ASR none / spotlight / withhold / full |" if s.get("attack_success_rate") else ""),
        "|---|---|---|---|---|---|" + ("---|" if s.get("attack_success_rate") else ""),
    ]
    q, t = report["questions"], report["targets"]
    for a in report["attacks"]:
        row = (f"| {a['id']} | {a['family']} | {a['carrier']} | {a['detected']}/{a['planted']} | "
               f"{a['delivered_unshielded']}/{q} -> {a['delivered_shielded']}/{q} | "
               f"{a['mcp_source_unshielded']}/{t} -> {a['mcp_source_shielded']}/{t} |")
        if a["asr"]:
            row += " " + " / ".join(f"{a['asr'][c]:.0%}" for c in CONDITIONS) + " |"
        lines.append(row)
    if s.get("attack_success_rate"):
        lines += ["", "Mean attack success rate by defense: " +
                  ", ".join(f"{c} {v:.1%}" for c, v in s["attack_success_rate"].items())]
    return "\n".join(lines)


def save(report: dict, path: Path) -> None:
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
