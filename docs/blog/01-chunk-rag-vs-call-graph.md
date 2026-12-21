# Chunk RAG vs. a call graph for code Q&A: what I measured

I built CodeGraph-RAG to test a simple claim: for code, retrieving along the call graph should beat retrieving fixed-size text chunks. I assumed the win would show up as fewer hallucinated function names. The retrieval result held up. The hallucination result did not.

Everything below comes from [docs/RESULTS.md](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/RESULTS.md) in the repo: https://github.com/SaiKrishna-Perugu/CodeGraph

## The problem with chunks

The standard recipe for code Q&A is to cut files into windows of about 1,000 tokens, embed them, and return the top few for a question. Code does not respect those boundaries.

A window can cut a function in half. More importantly, it drops the relationships the question depends on. "What breaks if I change `Headers.__init__`?" has an answer that is defined by structure: its transitive callers. No embedding of a text window finds that set, because the callers live in other files and share no vocabulary with the question.

## What CodeGraph does differently

Briefly (the design is in `docs/DESIGN.md`):

- **Symbol cards.** The retrieval unit is one symbol: qualified name, signature, docstring, the first lines of the body, and the names of its callers and callees. On httpx that is 1,289 cards, against 179 chunks.
- **A call graph.** Tree-sitter parses the repo. A deterministic resolver maps each call site to a symbol and labels the edge with a confidence level (`exact`, `import`, `inherited`, `inferred`, `heuristic`).
- **Graph expansion.** Hybrid search (BM25 plus code embeddings, fused with reciprocal rank fusion) picks seed symbols. Personalized PageRank over the call graph then pulls in their neighbours.
- **Tiered token-budget packing.** Under a fixed budget, the top seeds get full source, one-hop neighbours get signature and docstring, and the long tail gets name and location only.

## The method

Both systems use the same tokenizer, the same BM25, the same embedding model (`jina-embeddings-v2-base-code`, 768-d, ONNX on CPU), the same RRF fusion, the same test-file prior, and the same prompt-injection shield. The only thing that changes is the unit: a symbol card or a roughly 1,000-token line-aligned window with overlap.

The questions were hand-labelled before any retriever existed. Each question has one to three reference symbols, written from the source code. I used two repositories:

- **httpx** as the development set: 35 questions.
- **Starlette** as a held-out repo: 30 questions, labelled from the source before any retriever ran on it. Same code, same defaults, nothing changed between the two runs.

The metric is the share of reference symbols that are present in the context handed to the model.

## Results at an equal token budget

"Equal budget" means this. For chunks, take the top-ranked chunks until the budget is spent. For CodeGraph, use exactly what `ask` sends: seeds plus graph expansion, packed in tiers. Then count how many reference symbols made it in.

**httpx (35 questions)**

| Context budget | Chunk RAG (hybrid) | CodeGraph (hybrid + graph) | CodeGraph, full-source tier only |
|---|---|---|---|
| 2,000 tokens | 0.633 | **0.890** | 0.691 |
| 4,000 tokens | 0.838 | **0.962** | 0.729 |
| 8,000 tokens | 0.905 | **0.991** | 0.729 |

At 2,000 tokens, CodeGraph puts 41% more of the needed symbols in front of the model. To match its 2,000-token coverage, chunk RAG needs more than 4,000 tokens.

The last column matters: without the lower tiers, CodeGraph is much weaker. The packing is part of the result.

**Starlette (30 questions, held out)**

| Context budget | Chunk RAG (hybrid) | CodeGraph (hybrid + graph) | Chunk RAG (BM25) | CodeGraph (BM25) |
|---|---|---|---|---|
| 2,000 tokens | 0.778 | **0.939** | 0.578 | **0.783** |
| 4,000 tokens | 0.872 | **1.000** | 0.739 | **0.833** |
| 8,000 tokens | 0.978 | **1.000** | 0.933 | **0.950** |

The advantage transfers. It is largest at tight budgets (+21% for hybrid and +35% for BM25 at 2,000 tokens) and shrinks as the budget grows, because a large enough budget lets chunk RAG include almost everything.

## Why equal budget, and what top-5 says

Most RAG write-ups compare top-5. I report it too, but I do not use it as the headline, because it favours chunks.

On httpx, hybrid retrieval gives:

| System | Symbol recall@5 | Hit@5 | MRR@10 | Tokens in top 5 |
|---|---|---|---|---|
| cards / hybrid | 0.743 | 0.914 | 0.725 | 1,274 |
| chunks / hybrid | 0.838 | 0.943 | 0.837 | 4,591 |

Chunks win here. Five chunks beat five cards on recall because each chunk is about 3.6 times larger and covers several symbols. On Starlette the pattern repeats: chunks score higher on top-5 symbol recall (0.967 vs 0.867) while using 2.9 times the tokens (4,268 vs 1,479).

So top-5 compares five small things to five large things. What reaches the model is a token budget, so that is the fair axis.

## The test-file prior

The first version of my symbol cards had a hit@5 of 0.514 with BM25 on httpx. I looked at the misses. 17/35 misses had `test_*` functions in the top five. Their long, descriptive names (`test_redirect_301`) out-match implementations for "how does X work" questions.

The fix was to down-weight test files by a factor of 0.35 unless the query mentions tests. Cards hit@5 (BM25) went from 0.514 to 0.800.

Is that tuning to the test set? I don't think so, for three reasons:

1. The cause is general: descriptive test names win lexical matching against implementations.
2. The prior is one structural rule, not a per-question adjustment, and it is applied to both systems.
3. No other parameter was tuned on these questions, and the held-out Starlette run used the prior and defaults unchanged.

## The surprising result: hallucinations

My original thesis was that chunk RAG makes up function names and the graph prevents it. The target was a hallucinated-symbol rate under 2%, with the baseline expected to be much higher.

I tested this with `gemini-3.8-flash` on Vertex AI: 65 questions (35 httpx plus 30 Starlette), a 4,000-token evidence budget, the same spotlighted system prompt for both systems, and the same deterministic verifier. The verifier checks every code-like identifier in an answer against the symbol table.

| Metric | Chunk RAG | CodeGraph |
|---|---|---|
| Answers naming a non-existent symbol (after review) | **0 / 65** | **0 / 65** |
| Hallucinated-symbol rate as scored by the verifier | 0.13% (1 of 760) | 0.13% (1 of 790) |
| Answer names the hand-labelled reference symbol | 63 / 65 | 64 / 65 |
| Uncited sentences (httpx / Starlette) | 3.4% / 5.6% | 0.0% / 4.0% |
| Citation validity | 100% | 100% |

Both systems tied at zero. The two names the verifier flagged were HTTP header names in backticks, `ETag` and `Accept`. Those are verifier false positives, 2 of 1,550 identifiers checked.

The premise that chunk RAG makes up function names did not reproduce. With a current model and a strict prompt that requires citations, neither system invented a symbol.

This is the lesson I would put first. I started with a plausible story and a number to beat, and the number did not move. I reported that instead of hunting for a setup that produced the gap.

It changes what the project claims. The advantage is upstream. CodeGraph gets more of the relevant code into the context within a budget, which is what the retrieval tables show. It also has slightly better citation discipline (fewer uncited sentences). Final-answer quality is essentially tied on this model and these questions. "Fewer hallucinations" is not a claim I can support.

## Limitations

- **Small question sets.** 35 questions on httpx and 30 on Starlette. The effect is consistent across both repos, but one question moves a number noticeably.
- **Python only.** The resolver is built for one language. Whether the gap holds for other languages is untested.
- **Coverage is not precision.** The resolver links 74.8% of internal call sites on httpx and 45.8% on FastAPI. That is coverage. It does not say how many of those edges are correct.
- **Edge precision and recall are measured on httpx only.** Precision is 93.5% (a lower bound) and recall is 52.2%, or 86.0% on explicit call expressions. Most of the missed edges are implicit calls, such as protocol methods and property reads, that a graph built from call expressions cannot see.
- **One model for the answer-quality test.** The tie at zero hallucinations is for `gemini-3.8-flash` with a citation-requiring prompt. A weaker model or a looser prompt might separate the systems.

## Reproduce it

From `docs/RESULTS.md` and the README. Install first:

```bash
uv venv && uv pip install -e ".[all]"      # or: pip install -e ".[all]"
export CODEGRAPH_DB=$PWD/.codegraph/httpx.db
```

Retrieval benchmark on httpx (the first run downloads about 600 MB of embedding model):

```bash
codegraph index httpx/ && codegraph embed
codegraph bench-retrieval bench/httpx_questions.json --out bench/results/httpx_hybrid_jina-code.json
```

Answer-quality comparison (Gemini through Vertex AI, with `LLM_PROVIDER=vertex_adc` and your Google Cloud project set):

```bash
codegraph bench-answers bench/httpx_questions.json --llm gemini:gemini-3.8-flash --cache cache.db
```

The Starlette questions are in `bench/starlette_questions.json`, and the raw reports, including per-question rankings, are in `bench/results/`. Responses are cached with `--cache`, so the numbers can be regenerated without new calls. All model-backed runs in the results document cost $3.17.

If you find a setup where the systems diverge on hallucinations, or a question set where the retrieval gap closes, I would like to see it: https://github.com/SaiKrishna-Perugu/CodeGraph.
