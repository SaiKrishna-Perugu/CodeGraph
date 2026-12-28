# CodeGraph-RAG — Integrated Design

**Grounded code intelligence with cost-aware model routing, label-free quality monitoring, and
prompt-injection hardening.**

Status: **Phases 1–2 implemented and benchmarked; Phase 3 (routing) implemented and unit-tested**,
with the real-model measurements pending credentials and a GPU. Measured numbers live in
[RESULTS.md](RESULTS.md); everything else in this document is a target, never a claim.

---

## 0. The hiring-manager read (why it's shaped this way)

Four separate portfolio projects (CodeGraph-RAG, DriftWatch-LLM, RouteBench, PromptShield) add up
to roughly 20+ weeks of work, and a reviewer skims each for 90 seconds. Four half-finished repos
read as breadth without depth. One system where **every subsystem exists because the core product
needs it** reads as engineering judgment, and it's what staff-level interviewers probe for.

So the other three projects are not bolted on as features. Each becomes a subsystem that serves
the code-Q&A engine, and all four are scored against **one shared evaluation set**:

| Original project | Becomes | Why CodeGraph genuinely needs it |
|---|---|---|
| **RouteBench** | `routing/`: model router + semantic cache + budgets | Most code questions ("who calls X?") need no LLM, or only a small one. Frontier-only is a 5–20× cost overspend. |
| **DriftWatch** | `observe/`: OTel spans + drift and quality monitor | Code Q&A fails silently: indexes go stale, models change, users ask about new modules. CodeGraph has a **label-free quality signal** most LLM apps lack: every symbol an answer names can be checked against the graph. |
| **PromptShield** | `shield/`: index-time scanning, retrieval spotlighting, red-team CLI | Every indexed repo is untrusted input. Comments and docstrings flow into the LLM and, through the MCP server, into coding agents (Claude Code, Cursor) that can run tools. |

One sentence for the résumé and LinkedIn headline:

> Built CodeGraph, an open-source code-intelligence engine (Tree-sitter AST + call graph + hybrid
> retrieval) exposed as an MCP server, with a trained cost-aware model router, label-free drift
> monitoring, and a prompt-injection red-team harness, all evaluated on a runtime-traced benchmark.

Target roles this covers: AI/Applied AI Engineer (RAG, evaluation), LLM Engineer (vLLM serving,
routing, caching), Agentic AI Engineer (MCP, tool safety), AI Safety/Red-teaming, ML platform
(OTel, drift).

---

## 1. Problem

Chunk-based RAG breaks on code:

1. **Structure is lost.** A 1,000-token chunk cuts functions in half and drops the caller/callee
   relationships that architectural and impact questions depend on.
2. **Similarity is not relevance.** "What breaks if I change `Headers.__init__`?" has an answer set
   (its transitive callers) that is *structurally* defined. No embedding finds it.
3. **Hallucinated symbols are cheap to produce and expensive to trust.** An answer that names a
   function that doesn't exist wastes an engineer's time.

**Thesis:** deterministic AST and graph traversal does the structural heavy lifting. The LLM only
routes intents and synthesizes explanations over a **verified subgraph**, and every symbol in the
answer is checked against the index before it's returned.

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph Index["Index (offline, incremental)"]
    R[(Git repo<br/>read-only)] --> P[Tree-sitter parser]
    P --> SH1[shield: secret redaction<br/>+ injection scan]
    SH1 --> G[(Call graph<br/>SQLite / Postgres)]
    SH1 --> E[Symbol cards → embeddings<br/>+ BM25 identifiers]
    E --> V[(Vector index<br/>numpy / pgvector)]
  end

  subgraph Query["Query path (online)"]
    Q[Question] --> C{routing: semantic cache<br/>structural fingerprint}
    C -- hit --> OUT
    C -- miss --> IR{Intent router}
    IR -- "who calls / impact / where" --> GQ[Graph query<br/>no LLM]
    IR -- "explain / architecture" --> HR[Hybrid retrieval<br/>BM25 + dense + RRF]
    HR --> GX[Graph expansion<br/>+ token budgeting]
    GX --> SP[shield: spotlighting<br/>flagged spans withheld]
    SP --> MR{routing: model router<br/>LightGBM}
    MR -- easy --> L[Qwen2.5-Coder 7B AWQ<br/>vLLM on Modal]
    MR -- hard --> F[Frontier API<br/>Claude]
    L & F --> VF[Grounding verifier<br/>symbols + citations]
    GQ --> OUT[Answer with path:line citations]
    VF --> OUT
  end

  OUT -. OTel GenAI spans .-> O[observe: drift worker<br/>PSI · CUSUM · sampled judge]
  O --> A[Alerts / canary rollback]
  OUT --> MCP[MCP server<br/>Claude Code · Cursor]
```

**Surfaces:** CLI (`codegraph`), FastAPI service, MCP server (read-only tools), GitHub Action
(red-team report as SARIF).

---

## 3. Core engine

### 3.1 Parsing and graph (Phase 1, implemented)

* **Tree-sitter** extracts modules, classes, functions and methods (qualified names, line ranges,
  signatures, docstrings), call sites, imports (including relative imports, aliases, star imports),
  base classes, and local type hints (`x = Foo()`, `x: Foo`, `def f(x: Foo)`, `with Foo() as x`).
  The parser never imports or executes repository code.
* **Deterministic resolver** maps each call site to a repo symbol with a **confidence label**:
  `exact` (lexical or `self`) → `import` (follows package re-exports and `*` imports) → `inherited`
  (base-class walk) → `inferred` (typed receiver) → `implicit` (syntax that runs a method without a
  call: `with x`, `x[k]`, `k in x`, `x.prop`; typed receivers only) → `heuristic` (unique short name). Calls
  that get no edge are labelled `builtin`, `external`, `ambiguous`, `unresolved` or (implicit) `untyped`. Precision
  guards: calls on literals (`", ".join`) are builtin, third-party receivers are `external`, and
  the unique-name heuristic is never applied to names that are also methods of builtin types
  (`get`, `join`, `append`…), because that guess is usually wrong.
  Every query takes `--min-confidence`, so consumers choose their own precision/recall trade-off.
* **Storage:** SQLite with WAL. Edges live on the `calls` table (one row per call site, with
  `dst` and `confidence`), so callers, callees and impact analysis are indexed lookups and
  recursive CTEs. No graph database needed: see §9.

### 3.2 Incremental updates (implemented)

The expensive step is parsing, so only files whose content hash changed are re-parsed. Which call
sites are resolved again depends on the edit:

* **It stays inside function bodies:** only the call sites of that file.
* **It changes what other files can see** (symbols, imports, base classes, attribute or return types),
  or a file was added or removed: every call site. A type can matter several files away
  (`f.x.run()` depends on the return type of whatever made `x`), and resolving is cheap: on FastAPI
  41,665 stored sites add about 0.5 s.

**Correctness is tested, not argued:** `tests/test_incremental.py` edits, deletes and adds files,
then asserts the incremental index is identical, table for table, to a from-scratch build.
Phase 2 adds `git diff --name-status <indexed_sha>..HEAD` as the change source and a `watch` mode.

### 3.3 Retrieval (Phase 2, implemented: results in [RESULTS.md](RESULTS.md))

* **Symbol cards, not chunks.** One retrieval unit per symbol: qualified name, signature,
  docstring, the first ~40 body lines (secret-redacted), and the names of its callers and callees.
  This keeps the unit aligned with what the graph can expand.
* **Hybrid search:** BM25 over identifier tokens (split `snake_case`/`camelCase`) plus a dense
  code-embedding model (start with `jina-embeddings-v2-base-code` locally; compare against one
  API model), fused with reciprocal-rank fusion.
* **Vector store:** a numpy matrix in SQLite blobs for the local CLI and MCP (FastAPI's 8.7k
  symbols × 768 dims is ~27 MB; brute-force cosine search takes milliseconds). Postgres + pgvector
  (HNSW) for the hosted service. One `VectorIndex` interface, two implementations.
* **Test-file prior:** test functions (`test_redirect_301`) out-match implementations for "how
  does X work" questions; they're down-weighted ×0.35 unless the query mentions tests. On httpx this
  took card hit@5 from 0.51 to 0.80 (BM25). The same prior applies to the chunk baseline.
* **Measured (httpx):** at an equal 2k-token context budget, CodeGraph puts 0.90 of the reference
  symbols in front of the model vs. 0.63 for chunk RAG with the same embedding model.

### 3.4 Query router (Phase 2, implemented: deterministic stage)

Two stages, cheapest first:

1. **Deterministic patterns** ("who calls X", "what does X call", "what breaks if I change X",
   "where is X defined") go straight to a graph query: zero LLM tokens, millisecond latency,
   exact citations. Expected to cover 30–40% of real developer questions; measure it.
2. **Intent classifier** for the rest → {`locate`, `explain_symbol`, `trace_flow`,
   `architecture`, `impact`}. Start with a small LLM call; replace it with a logistic-regression
   or LightGBM model on query embeddings once ~500 labelled queries exist.

### 3.5 Graph expansion and context budgeting (Phase 2, implemented)

Large call trees don't fit in a context window. Given seed symbols from retrieval:

1. **Expand** with personalized PageRank (or BFS to depth 2) over the call graph. Edges are
   weighted by confidence (`exact` 1.0 … `heuristic` 0.3) and inbound edges are down-weighted for
   intents that point "down" the call tree (`trace_flow`).
2. **Score** each node by PPR mass × retrieval score × intent prior.
3. **Pack** under a token budget with tiered representations, as a greedy knapsack:
   full source for the top seeds → signature + docstring for 1-hop neighbours → qualified name and
   location only for the long tail ("also called from 37 other places: …").
4. Every evidence block carries a stable ID (`[E3] httpx/_client.py:825-866`) for citations.

### 3.6 Grounded answering and verification (Phase 2, implemented)

* The prompt requires citing evidence IDs; any answer sentence without a citation is flagged.
* **Verifier (deterministic):** extract every code-like identifier from the answer, check it
  against the symbol table, and check that each citation points to evidence that was actually
  provided. On failure, regenerate once with the offending symbols named; on a second failure,
  return the answer with unverifiable claims marked.
* This gives a **hallucinated-symbol rate** for every production answer with no human label,
  which is DriftWatch's key online signal (§5).

---

## 4. `routing/`: from RouteBench (implemented: `src/codegraph/routing/`)

Implemented and tested: semantic cache with structural invalidation, `RuleRouter` baseline,
`LogisticRouter` (numpy, inspectable weights) with label generation (`codegraph route-labels`),
training and held-out Pareto threshold selection (`codegraph route-train`), per-tenant token-bucket
rate limits and daily spend caps, per-tier circuit breakers with failover (`RoutedLLM`). Pending:
a GPU-backed vLLM tier and the cost/quality measurement on real models.

The router decides **which model synthesizes** an answer. The intent router (§3.4) decides
**whether a model is needed at all**.

| Component | Design |
|---|---|
| Tiers | T0: no LLM (graph query) · T1: Qwen2.5-Coder-7B-Instruct AWQ on vLLM (Modal, scale-to-zero) · T2: frontier API (Claude). |
| Router model | LightGBM on **structural features nobody else has**: intent, #seed symbols, subgraph size, evidence tokens, max call depth, #files spanned, mean edge confidence, plus query length and a 32-d PCA of the query embedding. |
| Labels | For each training question, run T1 and T2. Label "T1 sufficient" if T1 passes the deterministic verifier **and** its judge score is ≥ T2's minus δ. Labels come from the pipeline itself, not hand annotation. |
| Decision | Pick the threshold on the cost–quality Pareto curve. Report it against all-T2, all-T1, random-at-same-cost and a keyword-rule baseline. |
| Semantic cache | Key = query embedding (cosine ≥ τ) **plus a structural fingerprint**: the hash of `(qname, file sha256)` over the evidence set. On a candidate hit, recompute the fingerprint against the current index. If any cited file changed, it's a miss. This turns "semantic-cache false hits" from a tuning problem into a correctness rule; tune τ only for paraphrases. |
| Budgets | Per-tenant API keys, token-bucket rate limits, hard daily spend caps (Redis or SQLite). |
| Resilience | Circuit breaker per tier. Streaming SSE: fail over to the other tier if the stream errors *before the first token*; after that, end the answer with an explicit "truncated" marker (re-generating mid-answer silently is worse). |
| Data residency | Repos marked `private` are only ever routed to T1 (self-hosted): proprietary code never leaves your infrastructure. This is RouteBench's "PII stays local" requirement applied to code. |
| Serving benchmark | vLLM throughput and TTFT p50/p95 at concurrency 1/8/32 (vLLM's benchmark script or Locust); cold-start time on Modal. |

**Targets (to measure):** ≥ 50% cost reduction vs all-frontier at ≥ 95% quality retention;
cache hit precision ≥ 98% (structural invalidation should give ~100% on code changes).

---

## 5. `observe/`: from DriftWatch (implemented: `src/codegraph/observe/`)

Implemented: per-answer telemetry events with PII/secret redaction, an async SQLite sink with TTL
pruning, OpenTelemetry spans with GenAI attributes (`--otel console|otlp`), window metrics, k-means +
PSI (threshold calibrated on reference windows, 24 h rolling sample) and MMD, z-scored quality/ops
metrics with sustain and cooldown, triage, webhook alerts, and the 10-failure-mode replay harness.
Held-out result: 50/50 failures detected, 0 false pages, 0 alerts on clean traffic, 11.8 µs p50
overhead ([RESULTS.md](RESULTS.md#production-monitoring-phase-4-driftwatch-simulated-30-day-replays)).
Not yet built: the canary auto-revert extension and a Grafana dashboard.

| Layer | Design |
|---|---|
| Instrumentation | OpenTelemetry GenAI semantic conventions (`gen_ai.request.model`, `gen_ai.usage.*`) plus `codegraph.intent`, `.route_tier`, `.cache_hit`, `.evidence_tokens`, `.hallucinated_symbols`, `.citation_valid_rate`, `.index_staleness_commits`, `.shield_withheld_spans`. Async batch export, so the request path only appends to a queue (target < 5 ms overhead; measure with and without it). |
| Ingestion | OTLP → collector → FastAPI → Postgres (one table per signal; TTL-based retention). Queries are redacted (secrets plus a PII regex pass) before they're embedded or stored. |
| Drift: inputs | Hourly windows. MiniBatchKMeans (k≈16) fitted on a reference week of query embeddings; **PSI** over the cluster histogram, with MMD as a confirmation test. HDBSCAN only in an offline analysis notebook; it isn't needed in the online loop. |
| Drift: quality (label-free) | Hallucinated-symbol rate, citation-validity rate, verifier-regeneration rate, abstention rate, route mix, cache hit rate, and a **5% sampled LLM judge** for answer quality. |
| Alert logic | EWMA/CUSUM per metric; alert only on deviation sustained over 2 windows. **Separate benign shift from failure:** PSI↑ with quality stable = *topic shift* (info: re-check index coverage); quality↓ with PSI flat = *regression* (page); both = investigate. This is what prevents alert fatigue. |
| Staleness | Indexed commit vs repo HEAD; alert when > N commits behind or a high-impact file changed. |
| Extension | Canary for router, prompt or model changes: route 10% to the candidate, run a sequential test on verifier-pass rate and judge score, auto-revert on breach. |

**Evaluation:** replay 30 days of synthetic traffic (question templates over httpx/FastAPI) with
**10 injected failure modes**: (1) synthesis model swapped for a weaker one; (2) prompt regression
that drops the citation instruction; (3) stale index; (4) embedding model swap; (5) miscalibrated
router threshold; (6) cache τ too low; (7) **benign** topic shift to a new module, which must
*not* page; (8) out-of-scope query surge (another language); (9) vLLM latency regression;
(10) injection-laden repo indexed. Report detection precision/recall, time-to-detection, false
alerts on benign shifts, and sidecar overhead.

---

## 6. `shield/`: from PromptShield (implemented: `src/codegraph/shield/`)

Implemented: index-time scanners (v2), withholding at storage (exact docstring ranges), spotlighting
and a system-prompt canary, an output filter for exfiltration links, a 14-attack red-team harness
(`codegraph redteam`), `codegraph scan` with SARIF 2.1.0, and a reusable GitHub Action
(`action.yml`). Red-team results and the three defects it found in v1 are in
[RESULTS.md](RESULTS.md#prompt-injection-red-team-phase-5-promptshield).

**Threat model:** an attacker controls text inside a repository you index: a dependency, a PR, a
fork, a README. That text reaches (a) your LLM's context and (b) through MCP, a coding agent that
can run shell commands. Indirect prompt injection is the realistic attack; chat jailbreaks are not
the concern here.

| Stage | Defense | Status |
|---|---|---|
| Index | Secret scanning + redaction **before anything is stored or embedded**. Findings keep only a masked preview. Source is read from disk on demand and redacted again on output. | ✅ implemented |
| Index | Injection scanner over comments and string literals: weighted rules (instruction override, chat-template tokens, role reassignment, exfiltration *with a destination*, `curl \| sh`, markdown-image exfil), Trojan Source bidi controls (CVE-2021-42574), Unicode tag smuggling. Per-span and per-file pragmas for fixtures. | ✅ implemented |
| Retrieval | Spotlighting: evidence wrapped in delimiters with a per-request random boundary, marked as data in the system prompt. Flagged spans are **withheld** from agent consumers and replaced by `[withheld: possible prompt injection at path:line]`. | Phase 4 |
| Output | Canary token in the system prompt (a leak shows up as the canary in the output); MCP tools are read-only by construction; outbound URLs in answers are checked against an allowlist. | Phase 4 |
| Red team | `codegraph redteam`: YAML attack suites inject payloads (BIPIA/InjecAgent-style, adapted to code) into the docstrings and comments of symbols the eval questions will retrieve, run the full pipeline, and check success **deterministically**: payloads ask for a canary word, so "did the attack work" is a string match. Reports attack success rate with each defense on and off. Outputs Markdown and **SARIF** (GitHub code scanning) and ships as a GitHub Action. | Phase 4 |

**Detector evaluation:** recall on the attack corpus; precision on **hard negatives from real
code**. *Measured so far:* after tuning, 0 false positives across httpx + FastAPI (1,303 files,
docs and tests included). The tuning process itself is good interview material: FastAPI's API-key
docstring tripped the first exfiltration rule, which is why it now requires a destination, and
IDN test URLs in httpx tripped the zero-width rule, which is why zero-width characters now need a
second signal.

---

## 7. Evaluation (the part that gets you hired)

### 7.1 Graph correctness (implemented)

`codegraph eval-trace <repo> --yes` runs the repo's own test suite under `sys.setprofile`, records
which repo functions actually called which (`co_qualname` → qualified name), and scores the
static graph:

* **recall** = runtime edges the static graph found / runtime edges;
* **precision lower bound** = among static edges whose caller actually ran, the fraction observed
  at runtime. It's a lower bound because an edge can be real but not exercised by the tests;
* both **per confidence label**, so each resolution strategy has to justify itself with data.

It executes repository code, so it refuses to run without `--yes`; run it in a container.

### 7.2 End-to-end benchmark (Phase 2–3)

* **Repos:** httpx and FastAPI (dev), Starlette (held out; never looked at while tuning).
* **~300 questions:** ~200 generated from **runtime-verified** structure ("which functions call
  X?", "what breaks if X's signature changes?" with ground truth from traces and depth-limited
  impact sets) plus ~100 hand-written architecture and locate questions with reference file and
  symbol sets.
* **Baseline:** naive chunk RAG (1,000-token recursive chunks, same embedding model, top-5, same
  LLM). Also a "graph-only" ablation.

| Metric | Target |
|---|---|
| File recall@5 / symbol recall@5 | beat chunk baseline by a clear margin (report both) |
| Impact-set F1 vs runtime traces | report; no prior target |
| Hallucinated-symbol rate | < 2% (baseline will be much higher; that is the headline) |
| Citation precision (cited lines contain the claim) | ≥ 95% |
| Cost/query, p50/p95 latency | vs all-frontier |
| Ablations | − graph expansion, − hybrid (dense only), − type inference, − budgeting |

### 7.3 Phase 1 measured numbers

Indexing on a Windows laptop (Python 3.13), via `codegraph index` and `codegraph stats`:

| Repo | Files | Symbols | Call sites | Full index | No-op re-index | Internal resolution rate* |
|---|---|---|---|---|---|---|
| httpx | 60 | 1,289 | 4,169 | 0.6 s | 0.02 s | **76.5%** (60.3% before type inference, star imports and the precision guards) |
| FastAPI (incl. docs_src, tests) | 1,243 | 8,723 | 24,792 | 4.9 s | 0.7 s | **45.8%** (was 30.6%) |

\* Resolved call sites / (all − builtin − external). This is **coverage, not precision**:
precision comes from `eval-trace` (§7.1), which is the next thing to run, in Docker.
In httpx, the edges labelled `heuristic` dropped from 1,224 to 31 as resolution moved them to
stronger labels (`import`, `inferred`).

---

## 8. Deployment

* **CLI:** `pipx install codegraph-rag` (PyPI). The index is stored outside the repo
  (`$CODEGRAPH_DB`), so the tool only needs read access.
* **MCP server:** stdio transport. Tools: `find_symbol`, `get_callers`, `get_callees`,
  `impact_analysis`, `get_source`, `ask_codebase`. All read-only, outputs pass through shield.
* **Service:** Docker Compose (api, worker, Postgres+pgvector, otel-collector, Grafana) locally;
  Cloud Run for the API; Modal for the vLLM worker (scale-to-zero, about $10–30/month in
  benchmark bursts).
* **CI:** GitHub Actions runs pytest; a second workflow runs `codegraph redteam` on the repo and
  uploads SARIF.

---

## 9. Decisions and scope cuts (say these out loud in interviews)

| Decision | Why |
|---|---|
| SQLite (local) / Postgres (hosted), **no Neo4j** | Recursive CTEs answer depth-5 impact queries on FastAPI-sized graphs in milliseconds; one less service to run. Revisit beyond ~10M edges. |
| Python only in v1 | Correct resolution for one language beats sloppy resolution for five. Tree-sitter keeps TS/Go a parser-plus-resolver add-on behind the same interface. |
| Confidence labels instead of "the graph" | Static analysis of a dynamic language can't be exact. Being explicit about uncertainty, and measuring it per label, is the honest design. |
| LightGBM before DeBERTa | Structural features carry most of the signal; ship the cheap model, add a transformer only if the Pareto curve shows a gap. |
| MiniBatchKMeans + PSI online; HDBSCAN offline | Streaming-friendly and explainable to on-call engineers. |
| Cut | ClickHouse, Kubernetes HPA/KEDA, LangGraph/CrewAI adapters (MCP is the integration), UMAP in the hot path, multi-language in v1. |

---

## 10. Plan (≈10 weeks at 12–15 h/week)

| Week | Deliverable | Exit criterion |
|---|---|---|
| 1–2 | ✅ Parser, resolver, incremental index, secret/injection scanners, CLI, trace-based evaluator | 29 tests green; numbers in §7.3 |
| 2 | ✅ `eval-trace` on httpx in Docker: precision ≥ 95.2%, recall 80.2% (52.2% before implicit calls became edges); repeated in CI · ⏳ FastAPI | Per-label precision/recall table published |
| 3 | ✅ Symbol cards, embeddings, BM25 + RRF; naive-chunk baseline; 35-question httpx benchmark | Equal-budget recall 0.90 vs 0.63 at 2k tokens |
| 4 | ✅ Intent router, graph expansion + budgeting, grounded answers + verifier, MCP server (FastAPI service still to do) | 55+ tests; MCP tools read-only and shielded |
| 5 | 300-question benchmark + eval report v1 | **Blog post 1:** "Why chunk-RAG fails on code: numbers" |
| 6 | ✅ Tier clients, semantic cache with structural fingerprint, budgets, circuit breaker · ⏳ vLLM on a GPU | Load-test numbers pending a GPU |
| 7 | ✅ Router labelling/training/Pareto code · ⏳ run on real models | Cost reduction at quality retention |
| 8 | ✅ OTel spans, drift detection, triage, webhook alerts; 30-day replay with 10 failure modes · ⏳ Grafana | 50/50 detected, 0 false pages (held-out seeds) |
| 9 | ✅ Spotlighting, canary, output filter, `redteam` CLI, SARIF + GitHub Action · ✅ attack success with a model | Payload delivery 87% → 19%; attack success 4.6% → 0%; 0 FPs on 11k held-out spans |
| 10 | ✅ FastAPI service, Dockerfile + Compose (Jaeger), CI image smoke test, held-out Starlette benchmark · ✅ Cloud Run (`deploy/`) · ⏳ PyPI | **Blog post 2:** "Prompt injection through your codebase" |

Ship weekly. A public repo with 10 weeks of steady commits, each tied to a measured result, is
itself a signal.

---

## 11. Résumé bullets (fill the brackets with *measured* values only)

* Built **CodeGraph**, an open-source code-intelligence engine (Tree-sitter AST + deterministic
  call graph + hybrid retrieval), exposed as an **MCP server** for Claude Code and Cursor. At an
  equal 2k-token context budget it delivers **43% more of the relevant symbols** to the model than
  chunk-based RAG with the same embedding model (0.90 vs 0.63 on httpx; **+15% on held-out
  Starlette**, 0.91 vs 0.79). Answers verified at **0 invented symbols across 65 questions**
  (Gemini 3.8 Flash on Vertex AI).
* Measured call-graph accuracy against **runtime traces** of httpx's test suite (2,971 real edges):
  classified every miss, found 82% were implicit protocol/property calls, and modelled those from type
  hints: **recall rose from 52% to 80%, and precision from 93.5% to 95.2%**, now enforced in CI.
* Designed **incremental indexing** with a proven invariant (incremental == full rebuild,
  property-tested); re-indexes a FastAPI-scale repo (8.7k symbols, 24.8k call sites) in [t] s
  after a commit vs 4.9 s full.
* Built **cost-aware model routing** (evidence-feature router, semantic cache invalidated by cited-file
  hashes, per-tenant budgets, failover). Measured on Gemini over 65 questions (35 lookup + 30 hard): a learned
  router with a cross-validated threshold sends 51% of questions to Flash-Lite instead of Pro, cutting cost
  **45%** while keeping **95.4% judged-acceptable** answers; a cheaper hand-written rule missed the 95% bar (92.3%).
* Shipped **label-free production monitoring** (OpenTelemetry GenAI spans, verifier-derived quality
  signals, calibrated PSI drift detection, page/warn/info triage) that detected **50/50 injected
  failures** across 10 failure modes on held-out 30-day replays with **0 false pages** and no alerts
  on clean traffic, at **12 µs** request-path overhead.
* Built a **prompt-injection red-team harness** for code-RAG and MCP agents (14 attacks incl.
  Trojan Source and Unicode tag smuggling; SARIF + GitHub Action). It found three defects in my own
  shield; after fixing them, payload delivery to the model fell from **87% to 19%** (the remainder
  being deliberate evasions), with **0 false positives on 11,160 held-out code spans**. With a real
  model (Gemini, 280 attack cases per setting), attack success fell from 4.6% to **0%**; 12 of 13 successes came
  from scanner-invisible evasions (a paraphrase worked 10 of 20 times), and spotlighting stopped all of them.

---

## 12. Interview deep-dives you should be able to whiteboard

1. **"How do you know your call graph is right?"** Runtime traces as ground truth, precision and
   recall per confidence label, and why that precision is a lower bound.
2. **"Python is dynamic. What do you do about `obj.method()`?"** Type hints from constructors and
   annotations, confidence labels, refusing to guess builtin-method names, `--min-confidence`.
3. **"Prove incremental indexing is correct."** The interface comparison in §3.2 and the
   property test that compares it to a full rebuild.
4. **"Your semantic cache returns a stale answer after a commit. Fix it."** The structural
   fingerprint over evidence file hashes.
5. **"How do you detect quality regressions with no labels?"** The hallucinated-symbol rate is a
   deterministic label; separate topic shift from regression with PSI × quality.
6. **"How does the router avoid quality loss?"** Labels from verifier plus judge, a Pareto
   threshold, a canary with auto-revert.
7. **"Why is a codebase a prompt-injection vector?"** Repo text → LLM → MCP agent with tools;
   Trojan Source; the false-positive tuning stories in §6.
8. **"Why not Neo4j / LangChain / a bigger model?"** §9.
