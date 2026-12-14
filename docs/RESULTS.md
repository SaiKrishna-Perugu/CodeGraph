# Results

Everything here was produced by commands in this repo on a Windows laptop (CPU only). Raw
reports, including per-question rankings, are in `bench/results/`. Numbers that need model
access or a GPU are listed under **Not yet measured**, never estimated.

## Retrieval: symbol cards + call graph vs. naive chunk RAG

**Setup.** httpx (master), 35 hand-labelled questions (`bench/httpx_questions.json`). The labels
(1–3 reference symbols per question) were written from the source *before* any retriever existed.
Both systems use the same tokenizer, the same BM25, the same embedding model
(`jina-embeddings-v2-base-code`, 768-d, ONNX on CPU), the same RRF fusion, the same test-file prior
and the same prompt-injection shield. The only difference is the unit: a symbol card (1,289) vs. a
~1,000-token line-aligned window with overlap (179).

```bash
codegraph index httpx/ && codegraph embed
codegraph bench-retrieval bench/httpx_questions.json --out bench/results/httpx_hybrid_jina-code.json
```

### What actually reaches the model: equal token budget

For chunks: the top-ranked chunks until the budget is spent. For CodeGraph: exactly what `ask` sends,
meaning the seeds plus personalized-PageRank graph expansion, packed in tiers (full source → signature
and docstring). Metric: the share of reference symbols present in the context.

| Context budget | Chunk RAG (hybrid) | **CodeGraph** (hybrid + graph) | CodeGraph, full-source tier only |
|---|---|---|---|
| 2,000 tokens | 0.633 | **0.890** | 0.691 |
| 4,000 tokens | 0.838 | **0.962** | 0.729 |
| 8,000 tokens | 0.905 | **0.991** | 0.729 |

At 2k tokens CodeGraph gets **41% more** of the needed symbols in front of the model. To match
CodeGraph's 2k-token coverage, chunk RAG needs more than 4k tokens.

### Ranking quality (top 5, unequal unit)

| System | Symbol recall@5 | Hit@5 | File recall@5 | MRR@10 | Tokens in top 5 |
|---|---|---|---|---|---|
| cards / BM25 | 0.643 | 0.800 | 0.929 | 0.514 | 1,421 |
| chunks / BM25 | 0.790 | 0.886 | 0.929 | 0.692 | 4,615 |
| cards / dense | 0.748 | **0.943** | 0.900 | 0.706 | 1,130 |
| chunks / dense | 0.848 | 0.971 | 0.957 | 0.775 | 4,381 |
| cards / hybrid | 0.743 | 0.914 | 0.929 | 0.725 | 1,274 |
| chunks / hybrid | 0.838 | 0.943 | 0.957 | 0.837 | 4,591 |

Read this table honestly: five chunks beat five cards on recall, because each chunk is about 3.6×
larger and covers several symbols. That's why the equal-budget table, not this one, is the headline.

### What moved the numbers (and how I avoided tuning to the test set)

| Change | Cards hit@5 (BM25) | Why it's general, not question-specific |
|---|---|---|
| Baseline symbol cards | 0.514 | — |
| Down-weight test files (×0.35) unless the query mentions tests | **0.800** | 17/35 misses had `test_*` functions in the top 5: their long descriptive names out-match implementations for "how does X work". Applied to both systems. |

No other parameter was tuned on these questions. A held-out repo (Starlette) is next, to confirm that
the prior and the defaults transfer.

## Call graph (Phase 1)

| Repo | Symbols | Call sites | Full index | No-op re-index | Internal resolution rate |
|---|---|---|---|---|---|
| httpx | 1,289 | 4,169 | 0.6 s | 0.02 s | 74.8% |
| FastAPI (incl. docs_src, tests) | 8,723 | 24,792 | 4.9 s | 0.7 s | 45.8% |

Resolution rate is coverage, not precision. Precision and recall come from `codegraph eval-trace`
(runtime traces), which executes the repo's tests and has to run in a container.

## Answer pipeline and routing (Phases 2–3): what is verified without a model

* Structural questions ("who calls / what does X call / what breaks if I change X / where is X defined")
  are answered from the graph, without an LLM, in under 1 s on httpx.
* Extractive answers on httpx verify at **0 hallucinated symbols** (the verifier checks every named
  identifier against the symbol table and the evidence).
* Code embeddings: 1,289 cards in 342 s on CPU, a one-time cost: vectors are content-addressed, so a
  re-index re-embeds only cards whose text changed (tested).
* Semantic cache: hits on exact and paraphrased questions and stays valid when unrelated files
  change; it is evicted the moment a cited file's hash changes (tested end to end).

## Production monitoring (Phase 4, DriftWatch): simulated 30-day replays

**What this measures:** the *detector*. Telemetry is simulated: realistic diurnal traffic (~300
questions/day) with real question text over 12 topics, embedded with the same embedder interface the
sink uses. Per-answer quality signals are drawn from baseline distributions, and each failure mode
shifts the signals that failure would shift in production (for example, a weaker model raises the
unknown-identifier rate; a prompt regression removes citations). The detector never sees which mode is
active. Seeds 0–2 were used while developing the detector; **all numbers below are on held-out seeds
3–7** (50 failure scenarios + 5 clean 30-day runs).

```bash
codegraph observe simulate --seeds 3,4,5,6,7 --ablation --out bench/results/driftwatch_heldout_seeds3-7.json
codegraph observe overhead
```

| Detector | Failures detected | Median time-to-detect | False pages | Alerts on clean traffic |
|---|---|---|---|---|
| Textbook PSI ≥ 0.25 on 6 h windows | 100% | 13.8 h | 0 | **4.6 per 30 days** (all spurious "topic shift") |
| PSI threshold calibrated on reference windows | 88% | 13.8 h | 0 | 0 |
| **Calibrated + 24 h rolling drift sample (shipped)** | **100%** | 15.1 h | **0** | **0** |

Why the ablation matters: with 12 clusters and about 50 questions per window, PSI is biased upward by
roughly (k−1)/n ≈ 0.22 *with no shift at all*, right at the textbook 0.25 threshold. That causes
alert fatigue. Calibrating the threshold on the reference windows' own PSI fixes the noise but loses
sensitivity; giving the distribution test a larger rolling sample (24 h) while quality metrics stay on
6 h windows recovers it.

| Failure mode (5 seeds each) | Detected | Median TTD | Alerts raised after onset |
|---|---|---|---|
| Weaker synthesis model | 5/5 | 11.1 h | page: regression |
| Prompt regression (citations dropped) | 5/5 | 10.1 h | page: regression |
| Stale index | 5/5 | 34.1 h | warn: index age, page: regression |
| Embedding model swap | 5/5 | 13.8 h | page: regression |
| Router miscalibration | 5/5 | 13.8 h | warn: frontier share |
| Cache threshold too low | 5/5 | 15.1 h | warn: cache hit rate |
| **Benign topic shift** | 5/5 | 33.1 h | **info only (never paged)** |
| Out-of-scope query surge | 5/5 | 64.1 h | page: shift with quality impact |
| Latency regression | 5/5 | 21.1 h | warn: latency p95 |
| Injection-laden repo indexed | 5/5 | 10.1 h | security: withheld spans |

Limitation: the out-of-scope surge is the slowest (64 h median), because the "shift with quality
impact" page requires drift and a quality breach to persist together.

**Overhead on the request path** (redact the question + enqueue; embedding and SQLite writes run on a
background thread): **11.8 µs p50, 27.7 µs p99** over 5,000 events, against a 5 ms budget.

## Not yet measured (needs credentials / GPU)

| Metric | Command | Needs |
|---|---|---|
| Hallucinated-symbol rate, LLM vs. chunk-RAG answers | `codegraph ask ... --llm anthropic --json` over the benchmark | `ant auth login` or `ANTHROPIC_API_KEY` |
| Router cost reduction at ≥95% quality | `codegraph route-labels` → `codegraph route-train` | frontier + local model (Ollama/vLLM) |
| vLLM TTFT / throughput | `vllm serve Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` + load test | GPU |
| Graph edge precision/recall per confidence label | `codegraph eval-trace httpx --yes` | Docker (runs httpx's test suite) |
