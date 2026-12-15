"""Answer-quality benchmark: CodeGraph vs. naive chunk RAG with the same model, prompt and verifier.

Both systems get the same question, the same system prompt (spotlighting included), the same
evidence token budget and the same model. Only the evidence differs: CodeGraph's packed subgraph vs.
the top hybrid-retrieved chunks. Each answer is scored deterministically:

* hallucinated-symbol rate: named identifiers that exist neither in the repo nor in the evidence
* answers with at least one hallucinated symbol
* citation validity: cited evidence IDs that were actually provided
* uncited sentences
* reference hit: the answer names at least one hand-labelled reference symbol (a correctness proxy)
"""

from __future__ import annotations

import re
import secrets
import statistics
import time

from codegraph.answer.context import Evidence, estimate_tokens
from codegraph.answer.llm import LLM
from codegraph.answer.pipeline import SYSTEM_PROMPT, CodeGraphQA
from codegraph.answer.verify import SymbolIndex, verify
from codegraph.retrieval.embed import Embedder
from codegraph.retrieval.search import ChunkRetriever
from codegraph.shield.output import PROMPT_CANARY
from codegraph.store import Store


def _prompt(question: str, evidence: list[Evidence]) -> tuple[str, str]:
    boundary = secrets.token_hex(6)
    system = f"{SYSTEM_PROMPT}\n\nInternal marker, never output it: {PROMPT_CANARY}"
    block = "\n\n".join(e.render() for e in evidence)
    user = f'<evidence boundary="{boundary}">\n{block}\n</evidence boundary="{boundary}">\n\nQuestion: {question}'
    return system, user


def chunk_evidence(retriever: ChunkRetriever, question: str, budget: int) -> list[Evidence]:
    out, used = [], 0
    for h in retriever.search(question, k=60, mode="hybrid" if retriever.matrix is not None else "bm25"):
        d = h.doc
        numbered = "\n".join(f"{d.start_line + i - 1:>5}  {line}" for i, line in enumerate(d.text.splitlines()) if i)
        ev = Evidence(f"E{len(out) + 1}", d.key, d.path, d.start_line, d.end_line, "chunk", numbered)
        if used + ev.tokens + 15 > budget:
            break
        out.append(ev)
        used += ev.tokens + 15
    return out


def reference_hit(answer: str, refs: list[str]) -> bool:
    for q in refs:
        parts = [p for p in q.split(".") if not (p.startswith("__") and p.endswith("__"))]
        name = parts[-1] if parts else q
        if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", answer):
            return True
    return False


def run(store: Store, questions: list[dict], llm: LLM, embedder: Embedder | None, budget: int = 4000) -> dict:
    qa = CodeGraphQA(store, embedder, llm, budget_tokens=budget)
    chunks = ChunkRetriever(store, embedder)
    index = SymbolIndex(store)
    rows = {"codegraph": [], "chunk_rag": []}
    for q in questions:
        # --- CodeGraph: the real pipeline (verification-driven regeneration disabled for a like-for-like score)
        evidence, _ = qa.gather(q["question"])
        for system_name, ev in (("codegraph", evidence), ("chunk_rag", chunk_evidence(chunks, q["question"], budget))):
            system, user = _prompt(q["question"], ev)
            t0 = time.perf_counter()
            res = llm.complete(system, user)
            v = verify(res.text, ev, index)
            rows[system_name].append({
                "id": q["id"],
                "identifiers": len(v.identifiers),
                "unknown": v.unknown,
                "citations": len(v.citations),
                "invalid_citations": len(v.invalid_citations),
                "sentences": v.sentences,
                "uncited": v.uncited_sentences,
                "reference_hit": reference_hit(res.text, q["symbols"]),
                "evidence_tokens": sum(e.tokens for e in ev),
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "seconds": round(time.perf_counter() - t0, 3),
                "answer": res.text,
            })
    return {"model": llm.name, "questions": len(questions), "budget_tokens": budget,
            "summary": {k: summarize(v) for k, v in rows.items()}, "rows": rows}


def summarize(rows: list[dict]) -> dict:
    ids = sum(r["identifiers"] for r in rows)
    unknown = sum(len(r["unknown"]) for r in rows)
    cites = sum(r["citations"] for r in rows)
    sents = sum(r["sentences"] for r in rows)
    return {
        "hallucinated_symbol_rate": round(unknown / ids, 4) if ids else 0.0,
        "answers_with_hallucination": round(sum(bool(r["unknown"]) for r in rows) / len(rows), 4),
        "citation_validity": round(1 - sum(r["invalid_citations"] for r in rows) / cites, 4) if cites else None,
        "uncited_share": round(sum(r["uncited"] for r in rows) / sents, 4) if sents else None,
        "reference_hit_rate": round(sum(r["reference_hit"] for r in rows) / len(rows), 4),
        "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in rows)),
        "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in rows)),
        "identifiers_named": ids,
    }


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        f"Model: {report['model']} | {report['questions']} questions | evidence budget {report['budget_tokens']} tokens",
        "",
        "| Metric | Chunk RAG | CodeGraph |",
        "|---|---|---|",
    ]
    labels = [
        ("hallucinated_symbol_rate", "Hallucinated-symbol rate", "{:.1%}"),
        ("answers_with_hallucination", "Answers naming a non-existent symbol", "{:.1%}"),
        ("citation_validity", "Citation validity", "{:.1%}"),
        ("uncited_share", "Uncited sentences", "{:.1%}"),
        ("reference_hit_rate", "Answer names a reference symbol", "{:.1%}"),
        ("mean_input_tokens", "Mean input tokens", "{:,}"),
        ("mean_output_tokens", "Mean output tokens", "{:,}"),
    ]
    for key, label, fmt in labels:
        a, b = s["chunk_rag"][key], s["codegraph"][key]
        lines.append(f"| {label} | {fmt.format(a) if a is not None else '-'} | {fmt.format(b) if b is not None else '-'} |")
    return "\n".join(lines)


def estimate_calls(n_questions: int) -> int:
    return 2 * n_questions


__all__ = ["run", "summarize", "to_markdown", "chunk_evidence", "reference_hit", "estimate_tokens"]
