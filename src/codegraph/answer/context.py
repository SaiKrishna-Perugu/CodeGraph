"""Graph expansion and context budgeting.

Retrieval finds *seed* symbols. Expansion spreads relevance along call edges and class membership
with personalized PageRank, so the callee that implements the behaviour (or the caller that
explains why it exists) is pulled in even when its text doesn't match the question. Packing then
fits the ranked subgraph into a token budget with tiered representations:

    full numbered source (top nodes) -> signature + docstring summary -> one-line mention

so a 200-node call tree degrades gracefully instead of being truncated at an arbitrary byte.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from codegraph.queries import GraphQueries
from codegraph.resolver import RESOLVED
from codegraph.store import Store

EDGE_WEIGHT = {"exact": 1.0, "import": 1.0, "inherited": 0.9, "inferred": 0.8, "implicit": 0.5, "heuristic": 0.3}
MEMBER_WEIGHT = 0.6  # class <-> its methods
MAX_NEIGHBORS = 25
CHARS_PER_TOKEN = 4  # rough estimate; exact counts come from the model's usage report


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def expand(
    store: Store, seeds: list[tuple[str, float]], hops: int = 2, alpha: float = 0.5, iters: int = 30
) -> list[tuple[str, float]]:
    """Personalized PageRank over the local call/membership graph around the seeds."""
    if not seeds:
        return []
    conn = store.conn
    adj: dict[str, dict[str, float]] = defaultdict(dict)

    def link(a: str, b: str, w: float) -> None:
        if a != b:
            adj[a][b] = max(adj[a].get(b, 0.0), w)
            adj[b][a] = max(adj[b].get(a, 0.0), w)

    frontier = {q for q, _ in seeds}
    seen = set(frontier)
    marks = ",".join("?" * len(RESOLVED))
    for _ in range(hops):
        nxt: set[str] = set()
        for q in frontier:
            rows = conn.execute(
                f"SELECT src, dst, confidence FROM calls WHERE (src = ? OR dst = ?) AND confidence IN ({marks}) "
                f"ORDER BY CASE confidence WHEN 'exact' THEN 0 WHEN 'import' THEN 1 WHEN 'inherited' THEN 2 "
                f"WHEN 'inferred' THEN 3 ELSE 4 END LIMIT {MAX_NEIGHBORS * 2}",
                (q, q, *RESOLVED),
            ).fetchall()
            for r in rows:
                link(r["src"], r["dst"], EDGE_WEIGHT[r["confidence"]])
                other = r["dst"] if r["src"] == q else r["src"]
                if other not in seen:
                    nxt.add(other)
            for r in conn.execute(
                "SELECT qname, parent, kind FROM symbols WHERE parent = ? OR qname = ?", (q, q)
            ).fetchall():
                if r["qname"] == q:
                    parent_kind = conn.execute("SELECT kind FROM symbols WHERE qname = ?", (r["parent"],)).fetchone()
                    if parent_kind and parent_kind["kind"] == "class":
                        link(q, r["parent"], MEMBER_WEIGHT)
                        if r["parent"] not in seen:
                            nxt.add(r["parent"])
                elif r["kind"] in ("method", "function"):
                    link(q, r["qname"], MEMBER_WEIGHT)
                    if r["qname"] not in seen:
                        nxt.add(r["qname"])
        seen |= nxt
        frontier = set(list(nxt)[: MAX_NEIGHBORS * 4])

    nodes = sorted(seen)
    total = sum(max(s, 0.0) for _, s in seeds) or 1.0
    p = defaultdict(float, {q: max(s, 0.0) / total for q, s in seeds})
    r = dict(p)
    for _ in range(iters):
        nr: dict[str, float] = defaultdict(float)
        for q in nodes:
            mass = r.get(q, 0.0)
            out = adj.get(q)
            if not mass or not out:
                continue
            wsum = sum(out.values())
            for nb, w in out.items():
                nr[nb] += alpha * mass * w / wsum
        for q in nodes:
            nr[q] += (1 - alpha) * p.get(q, 0.0)
        r = nr
    # Module nodes are containers, not answers; keep them only if they were seeds.
    seed_set = {q for q, _ in seeds}
    kinds = dict(conn.execute(f"SELECT qname, kind FROM symbols WHERE qname IN ({','.join('?' * len(nodes))})", nodes).fetchall())
    ranked = [(q, s) for q, s in r.items() if s > 0 and (kinds.get(q) != "module" or q in seed_set)]
    return sorted(ranked, key=lambda kv: (-kv[1], kv[0]))


@dataclass(frozen=True)
class Evidence:
    id: str  # "E1"
    qname: str
    path: str
    start_line: int
    end_line: int
    tier: str  # source | summary | mention
    text: str

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def render(self) -> str:
        return f"[{self.id}] {self.qname} ({self.citation}, {self.tier})\n{self.text}"


def pack(
    queries: GraphQueries,
    ranked: list[tuple[str, float]],
    budget_tokens: int = 6000,
    n_source: int = 5,
    max_source_lines: int = 80,
) -> list[Evidence]:
    conn = queries.conn
    out: list[Evidence] = []
    used = 0
    mentions: list[str] = []
    for qname, _ in ranked:
        row = conn.execute(
            "SELECT path, start_line, end_line, signature, docstring, kind FROM symbols WHERE qname = ?", (qname,)
        ).fetchone()
        if row is None:
            continue
        eid = f"E{len(out) + 1}"
        candidates = []
        if len([e for e in out if e.tier == "source"]) < n_source and row["kind"] != "module":
            src = queries.source(qname, max_lines=max_source_lines)
            if src:
                candidates.append(("source", src))
        doc = (row["docstring"] or "").strip().split("\n\n")[0][:400]
        summary = "\n".join(x for x in (row["signature"], doc) if x) or row["kind"]
        candidates.append(("summary", summary))
        for tier, text in candidates:
            ev = Evidence(eid, qname, row["path"], row["start_line"], row["end_line"], tier, text)
            if used + ev.tokens + 15 <= budget_tokens:
                out.append(ev)
                used += ev.tokens + 15
                break
        else:
            mentions.append(f"{qname} ({row['path']}:{row['start_line']})")
    if mentions:
        text = "Also related (not expanded): " + "; ".join(mentions[:60])
        while mentions and used + estimate_tokens(text) > budget_tokens:
            mentions.pop()
            text = "Also related (not expanded): " + "; ".join(mentions[:60])
        if mentions:
            out.append(Evidence(f"E{len(out) + 1}", "(related symbols)", "-", 0, 0, "mention", text))
    return out
