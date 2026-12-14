"""Retrieval benchmark: symbol cards + graph vs. naive chunk RAG, on hand-labelled questions.

Two comparisons, because "top-5 results" is not a fair unit when a chunk is 10x bigger than a card:

1. Rank quality (top-k): symbol recall@k, hit@k, file recall@k, MRR@10, and tokens consumed.
2. Equal token budget: give both systems the same context budget and measure how many reference
   symbols actually reach the model. For chunks: top chunks until the budget is spent. For
   CodeGraph: the packed evidence (seeds + graph expansion, tiered), i.e. what `ask` really sends.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from codegraph.answer.context import estimate_tokens, expand, pack
from codegraph.queries import GraphQueries
from codegraph.retrieval.embed import Embedder
from codegraph.retrieval.search import ChunkRetriever, Hit, SymbolRetriever
from codegraph.store import Store


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def _sym_locations(store: Store, qnames: list[str]) -> dict[str, tuple[str, int, int]]:
    out = {}
    for q in qnames:
        r = store.conn.execute("SELECT path, start_line, end_line FROM symbols WHERE qname = ?", (q,)).fetchone()
        if r:
            out[q] = (r["path"], r["start_line"], r["end_line"])
    return out


def _covered_by_chunks(refs: dict[str, tuple[str, int, int]], hits: list[Hit]) -> set[str]:
    """A reference symbol counts as retrieved if its definition line falls inside a retrieved chunk."""
    got = set()
    for q, (path, start, _) in refs.items():
        if any(h.doc.path == path and h.doc.start_line <= start <= h.doc.end_line for h in hits):
            got.add(q)
    return got


def run(
    store: Store,
    questions: list[dict],
    embedder: Embedder | None,
    k: int = 5,
    budgets: tuple[int, ...] = (2000, 4000, 8000),
) -> dict:
    t0 = time.perf_counter()
    sym = SymbolRetriever(store, embedder)
    chunk = ChunkRetriever(store, embedder)
    build_s = time.perf_counter() - t0
    queries = GraphQueries(store)
    modes = ["bm25"] + (["dense", "hybrid"] if embedder is not None else [])

    rank_rows: dict[str, list[dict]] = {}
    budget_rows: dict[str, list[dict]] = {}
    per_question = []
    for q in questions:
        refs = _sym_locations(store, q["symbols"])
        ref_files = {p for p, _, _ in refs.values()}
        record = {"id": q["id"]}
        for mode in modes:
            # --- symbol cards
            hits = sym.search(q["question"], k=10, mode=mode)
            top = [h.key for h in hits[:k]]
            first = next((i for i, h in enumerate(hits, 1) if h.key in refs), None)
            rank_rows.setdefault(f"cards/{mode}", []).append({
                "recall": len(set(top) & set(refs)) / len(refs),
                "hit": float(bool(set(top) & set(refs))),
                "file_recall": len({h.doc.path for h in hits[:k]} & ref_files) / len(ref_files),
                "mrr": 1 / first if first else 0.0,
                "tokens": sum(estimate_tokens(h.doc.text) for h in hits[:k]),
            })
            record[f"cards/{mode}"] = top
            # --- chunks
            chits = chunk.search(q["question"], k=10, mode=mode)
            covered = _covered_by_chunks(refs, chits[:k])
            cfirst = next((i for i, h in enumerate(chits, 1) if _covered_by_chunks(refs, [h])), None)
            rank_rows.setdefault(f"chunks/{mode}", []).append({
                "recall": len(covered) / len(refs),
                "hit": float(bool(covered)),
                "file_recall": len({h.doc.path for h in chits[:k]} & ref_files) / len(ref_files),
                "mrr": 1 / cfirst if cfirst else 0.0,
                "tokens": sum(estimate_tokens(h.doc.text) for h in chits[:k]),
            })

        # --- equal token budget (best available mode for both systems)
        mode = modes[-1]
        chits = chunk.search(q["question"], k=60, mode=mode)
        shits = sym.search(q["question"], k=8, mode=mode)
        ranked = expand(store, [(h.key, h.score) for h in shits])
        seed_keys = [h.key for h in shits]
        ordered = [(s, 1.0) for s in seed_keys[:3]] + sorted(
            [(n, s) for n, s in ranked if n not in seed_keys[:3]], key=lambda kv: -kv[1]
        )
        for budget in budgets:
            used, picked = 0, []
            for h in chits:
                t = estimate_tokens(h.doc.text)
                if used + t > budget:
                    break
                picked.append(h)
                used += t
            budget_rows.setdefault(f"chunks/{mode}@{budget}", []).append(len(_covered_by_chunks(refs, picked)) / len(refs))
            ev = pack(queries, ordered, budget_tokens=budget)
            in_ctx = {e.qname for e in ev if e.tier in ("source", "summary")}
            in_ctx_source = {e.qname for e in ev if e.tier == "source"}
            budget_rows.setdefault(f"codegraph/{mode}@{budget}", []).append(len(in_ctx & set(refs)) / len(refs))
            budget_rows.setdefault(f"codegraph-source-only/{mode}@{budget}", []).append(
                len(in_ctx_source & set(refs)) / len(refs)
            )
        per_question.append(record)

    def agg(rows: list[dict]) -> dict:
        return {m: round(statistics.mean(r[m] for r in rows), 4) for m in rows[0]}

    return {
        "questions": len(questions),
        "k": k,
        "embedder": embedder.name if embedder else None,
        "index_build_s": round(build_s, 2),
        "cards": len(sym.docs),
        "chunks": len(chunk.docs),
        "rank": {name: agg(rows) for name, rows in rank_rows.items()},
        "equal_budget_recall": {name: round(statistics.mean(v), 4) for name, v in budget_rows.items()},
        "per_question": per_question,
    }


def to_markdown(report: dict) -> str:
    lines = [
        f"Questions: {report['questions']} | embedder: {report['embedder']} | "
        f"{report['cards']} symbol cards vs {report['chunks']} chunks",
        "",
        f"| System | Symbol recall@{report['k']} | Hit@{report['k']} | File recall@{report['k']} | MRR@10 | Tokens (top {report['k']}) |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in report["rank"].items():
        lines.append(f"| {name} | {m['recall']:.3f} | {m['hit']:.3f} | {m['file_recall']:.3f} | {m['mrr']:.3f} | {m['tokens']:.0f} |")
    lines += ["", "| Equal token budget | Reference symbols in context |", "|---|---|"]
    for name, v in report["equal_budget_recall"].items():
        lines.append(f"| {name} | {v:.3f} |")
    return "\n".join(lines)
