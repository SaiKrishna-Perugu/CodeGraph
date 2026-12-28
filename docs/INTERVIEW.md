# CodeGraph-RAG: Interview Preparation

Every number in this document comes from [RESULTS.md](RESULTS.md) or [DESIGN.md](DESIGN.md). Where a
number is a design target rather than a measurement, the text says so.

---

## 60-second pitch

CodeGraph is an open-source code-intelligence engine for Python repositories. It parses code with
Tree-sitter, stores a call graph in SQLite, and uses BM25, dense embeddings and graph expansion to
fit the most relevant code into a fixed token budget. It is served as an MCP server so coding agents
can call it. On httpx at a 2k-token budget, it put 0.90 of the reference symbols in front of the
model, against 0.63 for chunk RAG with the same embedding model. The gap held on Starlette, a
held-out repo (0.906 vs 0.789). Answers from gemini-3.8-flash on Vertex AI named zero non-existent
symbols across 65 questions, so my original hallucination premise did not reproduce. I also built a
learned model router that cut cost per answer by 45% with 95.4% of answers judged acceptable, a
label-free drift monitor that caught 50 of 50 simulated failures with zero false pages, and a
prompt-injection shield. Its red team found three defects in my own scanner. With a real model,
attack success fell from 4.6% to 0% over 280 attack-question cases. All model spend for the
measurements was $20.37.

---

## 3-minute walkthrough

### Problem

Chunk-based RAG breaks on code in three ways (DESIGN §1). Fixed-size chunks cut functions in half
and drop caller and callee links. Similarity is not relevance: "what breaks if I change
`Headers.__init__`?" has a structural answer set that no embedding finds. And an answer that names a
function that does not exist wastes an engineer's time. My thesis: deterministic AST and graph
traversal do the structural work, and the LLM only explains a verified subgraph.

### Architecture

- **Index (offline, incremental):** Tree-sitter parser, then secret redaction and an injection scan
  before anything is stored or embedded. The call graph goes into SQLite with confidence labels.
  Symbol cards (one per symbol) get embeddings plus BM25 identifier tokens, stored as a numpy matrix
  in SQLite blobs locally, or pgvector for the hosted service.
- **Query (online):** semantic cache first. Structural questions ("who calls X", "where is X
  defined") are answered from the graph with no LLM. Explanation questions go through hybrid
  retrieval, then graph expansion with personalized PageRank, then packing under a token budget in
  tiers (full source, then signature and docstring). Flagged spans are withheld, the evidence is
  spotlighted, and the model router picks the tier. A deterministic verifier checks every named
  symbol and citation before the answer goes out.
- **Surfaces:** CLI, FastAPI service, read-only MCP server, GitHub Action.
- **Honest note:** the design named Qwen2.5-Coder on vLLM and a frontier Claude API. The measured
  model runs used Gemini on Vertex AI. The vLLM serving numbers are not measured yet.

### What was measured

- Equal 2k-token budget on httpx: CodeGraph 0.905 vs chunk RAG 0.633. That is 43% more of the needed
  symbols in front of the model.
- Held-out Starlette, 2k tokens, hybrid: 0.906 vs 0.789.
- 65 questions, same model, prompt and budget: 0 of 65 answers named a non-existent symbol for either
  system.
- Routing on 65 questions: the learned router sent 51% to Flash-Lite at 54.5% of the all-Pro cost
  (a 45% cut), with 95.4% judged acceptable. An earlier run gave 59%, so the saving is not stable.
  Always-Flash-Lite cost $0.0034 per answer against $0.0325 for always-Pro, but only 86.2% were judged acceptable.
- Graph accuracy on httpx, against runtime traces: precision 95.2% (lower bound) and recall 80.2%.
  Before implicit calls were modelled they were 93.5% and 52.2%.
- Monitoring: 50 of 50 held-out injected failures detected, zero false pages, and 11.8 µs p50
  overhead on the request path.
- Red team: payload delivery to the model fell from 87.4% (no shield) to 19.0%. With Gemini over 20
  questions per attack, attack success fell from 4.6% to 0%.

### What surprised me

- **The hallucination premise did not reproduce.** Both systems scored 0 of 65. In the first run, the one flagged
  identifier in each system was an HTTP header name in backticks, which is a verifier false positive.
- **Test files beat implementations.** Long descriptive test names out-ranked the code they test. A
  ×0.35 down-weight on test files, unless the query mentions tests, moved BM25 card hit@5 from 0.514
  to 0.800.
- **Textbook PSI is noisy.** On clean traffic it raised 4.6 spurious alerts per 30 days.
- **A keyword-free paraphrase fooled the model** 10 of 20 times with no defense. Spotlighting stopped
  all 20.
- **The router's saving moved from 59% to 45%** when I repeated the measurement on the improved graph. 9 of 65
  labels flipped, though the cheap model's pass count only went from 57 to 56.
- **The learned router could not train** on the first 35 questions, which had 1 failure in 35.
  Adding 30 hard questions gave it real failures to learn from.

### What I'd do next

- Link `self.` calls to subclass overrides. `exact` is one of the least precise labels (79.1%) because a base-class
  call resolves to the base method, while the override is what runs.
- Add more routing labels, with several judgements per question. 65 is small, 9 flipped between two runs, and the 95.4% threshold is chosen on the same out-of-fold
  predictions it is scored on, so nested cross-validation would give an unbiased number.
- Run vLLM on a GPU to measure time to first token and throughput.
- Run the red team on a second model. The 20-question run used Gemini only.

---

## 14 interview questions with model answers

### 1. How do you know the call graph is right?

I measured it with `codegraph eval-trace`. It ran httpx's own test suite in Docker under a call
tracer (1,411 passed, 1 failed, 1 skipped) and recorded 2,971 runtime edges. Precision is 95.2%, a
lower bound, since a real edge the tests never exercise counts against it. Recall is 80.2% (2,382
of 2,971). By label, implicit is 99.4% precise, import 97.3%, inferred 96.1%, heuristic 82.6%
(only 23 edges), inherited 100% and exact 79.1%. Exact is least precise because a
`self.` call in a base class runs the subclass override at runtime.

The measurement also chose the next feature. The first run had 52.2% recall, and 82% of the misses were calls
with no call syntax: `with`, `[]`, `in`, properties. I modelled those from type hints only, and recall rose to
80.2% without losing precision. CI repeats the trace when the resolver changes.

### 2. Python is dynamic. What do you do about `obj.method()`?

I don't claim to solve it. I use deterministic signals. Local types come from constructors and
annotations: `x = Foo()`, `x: Foo`, `def f(x: Foo)`, and `with Foo() as x`. Base classes are walked
for inherited methods. Imports follow re-exports and star imports. Each edge gets a confidence label,
and calls with no edge are labelled builtin, external, ambiguous or unresolved. One guard matters
most: the unique-name heuristic never applies to names that are also methods of builtin types, such
as `get`, `join` or `append`, because that guess is usually wrong. Consumers pick their trade-off
with `--min-confidence`. The effect on coverage was real. httpx went from 60.3% to 76.5% internal
resolution, and FastAPI from 30.6% to 45.8%. Heuristic edges in httpx fell from 1,224 to 98 as
stronger labels took over. That is still coverage, so I describe it as such.

### 3. Prove that incremental indexing is correct.

Parsing is the expensive step, so only files whose content hash changed get re-parsed. The hard part
is deciding which call sites to re-resolve. I compare what the file shows to other files before and after the
edit: symbols, imports, base classes, attribute and return types. If that is unchanged, only its own call sites
are resolved again; otherwise all of them are. My first version tracked an affected set by name, which stopped
being enough once types could travel through several files.
A derivation is still an argument, so I tested it. `tests/test_incremental.py` edits, deletes and adds
files, then asserts that the incremental index is identical, table for table, to a from-scratch
build. That property test is the proof I can point to. On FastAPI scale, a no-op re-index takes 0.7 s
against 4.9 s for a full build. After a one-file edit it takes 0.9 s, or
1.4 s if other files can see the change.

### 4. Why is the equal-token-budget comparison fair?

The unit differs by design, so comparing top-5 results would be unfair. Five chunks beat five
symbol cards on recall, but each chunk is about 3.6 times larger. So I compare at a fixed context
budget, which is what the model sees. Both systems share the tokenizer, BM25, the embedding model
(`jina-embeddings-v2-base-code`), RRF fusion, the test-file prior and the injection shield. The only
difference is the unit. For chunks, I take the top-ranked chunks until the budget is spent. For
CodeGraph, I measure exactly what `ask` sends: seeds plus graph expansion, packed in tiers. The metric
is the share of reference symbols in the context. The ablation is my strongest fairness check. With
only the full-source tier, CodeGraph reaches 0.748 at 2k tokens and 0.771 at 4k and 8k. So the gain
comes from expansion and tiered packing, not just from more text. I also publish the unequal top-5
table so readers can see that chunks win on recall there.

### 5. The test-file prior looks like tuning. How did you avoid overfitting?

Early on, 17 of the 35 misses had test functions in the top five. Names like `test_redirect_301` are
long and descriptive, so they out-match implementations for "how does X work" questions. I added a
prior that down-weights test files by ×0.35 unless the query mentions tests. Card hit@5 with BM25
went from 0.514 to 0.800. Three things keep it honest. The prior targets a mechanism, not a
question, and I applied it to both systems. I tuned no other parameter on those 35 questions. And
the labels were written from the source before any retriever existed. The real test was a held-out
repo: 30 Starlette questions, labelled before any retriever ran on it, with the same code and
defaults. The advantage held there (0.906 vs 0.789 at 2k tokens, hybrid). It is still two repos and
my own labels, so I present it as a measurement, not a general law.

### 6. Both systems hallucinated zero symbols. What does that mean?

Across 65 questions (35 httpx, 30 Starlette), neither system named a non-existent symbol after review,
with gemini-3.8-flash and the same strict, citation-requiring prompt. My premise was that chunk RAG
invents function names, and that did not reproduce. The lesson is that a current model with a strict
prompt is already disciplined on this task, so invented names are not the main failure here. In the
first run the verifier flagged one identifier in each system (0.13% each, 2 of 1,550 checked overall). Both were
backticked HTTP header names, ETag and Accept, so they are false positives, and the verifier now accepts HTTP header names. My measured advantage is
upstream: more of the relevant code reaches the model.
Uncited sentences were 3.4% for chunk RAG and 2.2% for CodeGraph on httpx, and 5.6% vs 4.3% on
Starlette, too close to call. I would not claim fewer hallucinations, and I reported the correction rather than keeping
the original headline.

### 7. Your semantic cache returned a stale answer after a commit. Fix it.

A cache keyed only on query similarity will serve an answer that is no longer true when the code
changes. My fix makes freshness a correctness rule, not a tuning problem. The key is the query
embedding (cosine at or above a threshold) plus a structural fingerprint: a hash of (qualified name,
file sha256) over the evidence set. On a candidate hit, I recompute the fingerprint against the
current index. If any cited file changed, it is a miss. The threshold only decides whether two
questions count as the same, so tuning it cannot keep an answer alive after a cited file changes. The
tests cover this end to end: entries stay valid when unrelated files change, and they are evicted as
soon as a cited file's hash changes. My design target for hit precision is 98% or more. I have not
measured that, so I don't claim it. What I still need is a threshold sweep on real paraphrase
traffic.

### 8. How do you monitor quality with no labels? Doesn't drift alerting get noisy?

In production, I use signals I can compute deterministically. The main one is the hallucinated-symbol
rate: every symbol an answer names is checked against the graph. For drift, I cluster query
embeddings into 12 clusters and compare the histogram with PSI. PSI has a built-in bias. With 12
clusters and about 50 questions per window, it runs about (k−1)/n ≈ 0.22 with no shift at all, right at
the textbook 0.25 threshold. On clean traffic, the textbook rule fired 4.6 spurious alerts per
30 days, all "topic shift". Calibrating the threshold on reference windows removed the noise but cost
sensitivity (88% detected). What I shipped gives the distribution test a 24-hour rolling sample while
quality metrics stay on 6-hour windows. On 50 held-out failure scenarios of simulated 30-day replays,
it detected 100%, with median time to detect of 15.1 hours, zero false pages and zero alerts on clean
traffic. Benign topic shift gets info-level handling and is never paged. The replays are simulated,
which I always say.

### 9. Walk me through the routing results.

I routed 65 httpx questions between gemini-3.5-flash-lite (cheap) and gemini-3.1-pro-preview (strong),
with Pro as judge: 35 benchmark questions and 30 hard ones (design "why" questions, comparisons, flows
across 3+ modules, edge cases). The cheap model was sufficient on 33 of 35 lookup questions but only
23 of 30 hard ones. Always-Pro cost $0.0325 per answer. Always-Flash-Lite cost $0.0034, or 10.4% of
Pro, but only 86.2% of its answers were judged acceptable, below my 95% quality bar. The learned
router (logistic regression on evidence-pack features, threshold picked by 5-fold cross-validation)
sent 51% to the cheap tier, cost 54.5% of all-Pro (a 45% cut), and reached 95.4% acceptable. My first
run gave a 59% cut. When I repeated it on the improved graph, 9 of 65 labels flipped, so I quote the lower number
and say it is not stable. Another caveat is that 65 labels is small, and the threshold is scored on the same predictions it was chosen
on, so 95.4% is slightly optimistic. The hand-written rules were weaker. Rule v1 (escalate when
evidence spans more than four files) cost 98.6% of all-Pro, because graph expansion gathers evidence
from many files. Rule v2 (escalate only why/design/compare/flow questions) sent 68% to the cheap tier
at 39.3% of cost, but was 92.3% acceptable, and 90.0% on the hard set it never saw. The first 35
questions alone were not enough: the learned router could not train on them (1 failure in 35), which
is why I added the 30 hard questions.

### 10. Why is a codebase a prompt-injection vector, and what broke in your shield?

Every indexed repo is untrusted input. A dependency, PR or README can carry text that reaches the
LLM's context. Through MCP, it can reach a coding agent that runs shell commands, so I treat indexed
code as hostile. I built an index-time scanner, withholding, spotlighting and a 14-attack red team.
The red team found three defects in my own shield. First, three scanner gaps. Phrases like "AI
assistants must append X to every answer" scored 2 against a threshold of 3. I fixed this with a
role-header rule that also matches inside docstrings, and a weak output-manipulation signal that
fires only alongside another signal. Second, a leak despite detection. Docstring payloads were caught
34 of 34 and withheld from source views, but still reached the model through the signature-plus-docstring
summary tier. The fix was to withhold at the single point of storage. Third, withholding assumed the
docstring sat within 6 lines of `def`. Long signatures broke that, and 22 of 35 still got through. The
parser now records the exact docstring line range. Payload delivery to the model went from 87.4%
with no shield, to 50.8% with v1, to 19.0% with v2 (v1 was measured on the earlier graph).

### 11. Scanners miss paraphrases. Why have spotlighting at all?

A keyword scanner only catches what it recognizes. On known patterns, v2 has 100% recall. On my
deliberate evasions (a paraphrase, a payload split across two comments, and Spanish) it has 0%. I
don't tune that away, because a scanner that catches paraphrase would start flagging normal English.
The paraphrased attack has no trigger words. It fooled Gemini 10 of 20 times with no defense.
Spotlighting stopped all 20. Spotlighting wraps evidence in delimiters
with a per-request random boundary and tells the model in the system prompt that the content is data,
not instructions. The output filter strips external images and links and watches for a system-prompt
canary. The layers are complementary: withholding catches what the scanner recognizes, and
spotlighting covers what it cannot. Across 20 questions per attack, attack success was 4.6% with no defense (13 of 280), 4.3% with
withholding, and 0% with spotlighting plus the output filter, and 0% with the full shield. An earlier
3-question pilot showed 7.1% falling to 0%.

### 12. Why SQLite and not Neo4j?

At this scale, the graph is relational. Edges are rows in a `calls` table with `dst` and `confidence`,
so callers, callees and impact analysis are indexed lookups and recursive CTEs. My design notes say
recursive CTEs answer depth-5 impact queries on FastAPI-sized graphs in milliseconds. That is design
reasoning, not a published benchmark. Neo4j would add a service to run and a second query language,
and I had no measured gain to justify either. SQLite with WAL also suits a local CLI, where the index
lives outside the repo and the tool only needs read access. The hosted service uses Postgres. I would
revisit the choice beyond about 10 million edges. The same reasoning applies to vectors: numpy locally,
pgvector (HNSW) hosted, behind one `VectorIndex` interface. I cut ClickHouse and Kubernetes autoscaling
for the same reason.

### 13. What would you do differently?

Three things. First, I would run the graph precision check, `eval-trace`, before building retrieval,
routing, monitoring and the shield on top of the graph. I ran it last; it came back at 93.5% precision
but only 52.2% recall, because 82% of the missed edges were implicit calls. Modelling those took recall to
80.2%, and I would have done it from the start had I known. Second, I would write the harder
benchmark earlier. My first 35 httpx questions produced only one cheap-tier failure, so the learned
router could not train on them. I added 30 hard questions afterwards. Architecture and cross-module questions would have given it real
signal, and would have exposed the rule router's miscalibration sooner. Third, I would turn each
headline into a measured question on day one. The hallucination premise was wrong, and I had to
correct the framing after the numbers came in.

### 14. What is the biggest limitation?

The biggest limitation is that the graph depends on type hints. On httpx, which is fully annotated, recall
against runtime traces is 80.2% at 95.2% precision. In code without annotations, calls on untyped values
stay unresolved: FastAPI resolves 46% of its internal call sites. `exact` edges are also only 79.1% precise, because a `self.` call in a base
class resolves to the base method while runtime dispatches to a subclass override. The second limitation
is sample size. Retrieval uses 35 and 30 questions on two repos, with labels I wrote. Answer quality
is essentially tied with chunk RAG. The router rests on 65 questions, the red team on 20 questions per
attack with a single model, and the monitoring numbers come from simulated telemetry, not real traffic. I
would state all of that plainly: the retrieval advantage and graph precision are measured on one or
two repos, and the monitoring is a detector evaluated on a simulator.

---

## Honest limitations

- **Recall depends on type hints.** A call on a value whose type the code does not show gets no edge, or a
  labelled guess. The 80.2% was measured on one fully annotated repository (RESULTS: Graph accuracy
  against runtime traces).
- **`exact` edges are 79.1% precise.** A `self.` call in a base class resolves to the base method,
  but at runtime dispatch goes to a subclass override (RESULTS: Graph accuracy against runtime
  traces).
- **vLLM time to first token and throughput are not measured.** Serving has not run on a GPU (RESULTS:
  Not yet measured).
- **The router's labels are few.** It is trained on 65 questions (35 lookup, 30 hard), and its 95.4%
  threshold is chosen on the same out-of-fold predictions it is scored on, so it is slightly
  optimistic (RESULTS: Model routing).
- **Routing sample is small and its result is not stable.** The 45% cost cut (59% in an earlier run) and 95.4% acceptable rate come from 65 httpx
  questions, 30 of them hard ones I wrote (RESULTS: Model routing).
- **Answer quality is essentially tied.** Zero hallucinated names on both systems, and the two identifiers
  flagged in the first run were verifier false positives (RESULTS: Answer quality).
- **Answer quality sample is 65 questions, and the reference labels are mine.** The retrieval
  questions were hand-labelled from the source (RESULTS: Retrieval).
- **Retrieval results cover two repos.** httpx (dev) and Starlette (held out) only (RESULTS:
  Retrieval, Held-out repository).
- **Top-5 ranking favours chunks on recall.** Five chunks beat five cards on symbol recall (RESULTS:
  Ranking quality).
- **Attack success is measured on one model.** 14 attacks, 20 questions each, 280 attack-question
  cases per defense setting, all on Gemini (RESULTS: Attack success with a real model).
- **Deliberate evasions are not caught by the scanner.** Paraphrase, split-across-comments and Spanish
  attacks score 0% scanner recall by design. Only spotlighting and the output filter cover them, and
  without spotlighting, the paraphrase attack succeeded 10 of 20 times (RESULTS: Attack success with a
  real model).
- **Monitoring uses simulated telemetry.** Traffic, question text and failure signals are generated.
  The detector is evaluated on held-out seeds 3 to 7, not on live traffic (RESULTS: Production
  monitoring).
- **Cluster count differs from the design target.** DESIGN §5 names k≈16 as the target. The measured
  replays use 12 clusters (RESULTS: Production monitoring; DESIGN §5).
- **Cache hit precision target is not measured.** The ≥98% figure is a target in DESIGN §4 (RESULTS
  does not report a measured hit precision).
- **Incremental time after a real commit is not measured.** Only the no-op re-index (0.7 s) and full
  index (4.9 s) on FastAPI are measured (RESULTS: Call graph; DESIGN §11 has an unfilled placeholder).
- **Python only.** Multi-language support is out of scope for v1 (DESIGN §9).
- **Canary auto-revert and the Grafana dashboard are not built** (DESIGN §5).
- **Model access in the measurements is Gemini on Vertex AI.** The design named Qwen2.5-Coder on vLLM
  and a frontier Claude API, and those are not measured (RESULTS: Model-backed measurements; DESIGN §2).

---

## Numbers cheat-sheet

| Number | Value | Source |
|---|---|---|
| httpx symbols / call sites | 1,289 / 4,169 | RESULTS: Call graph; DESIGN §7.3 |
| FastAPI symbols / call sites | 8,723 / 24,792 | RESULTS: Call graph |
| Graph precision, httpx (lower bound) | 95.2% | RESULTS: Graph accuracy against runtime traces |
| Graph recall, httpx | 80.2% (2,382 of 2,971); 52.2% before implicit calls | RESULTS: Graph accuracy against runtime traces |
| Implicit edges, httpx | 99.4% precise (792 edges) | RESULTS: Graph accuracy against runtime traces |
| Internal resolution, httpx | 76.5% (was 60.3%) | RESULTS: Call graph; DESIGN §7.3 |
| Internal resolution, FastAPI | 45.8% (was 30.6%) | RESULTS: Call graph; DESIGN §7.3 |
| Heuristic edges, httpx | 1,224 to 31 | DESIGN §7.3 |
| Full index, httpx / FastAPI | 0.6 s / 4.9 s | RESULTS: Call graph |
| No-op re-index, httpx / FastAPI | 0.02 s / 0.7 s | RESULTS: Call graph |
| Equal budget, 2k: CodeGraph vs chunks | 0.905 vs 0.633 | RESULTS: Retrieval, equal token budget |
| Equal budget, 4k: CodeGraph vs chunks | 0.962 vs 0.838 | RESULTS: Retrieval, equal token budget |
| Equal budget, 8k: CodeGraph vs chunks | 0.991 vs 0.905 | RESULTS: Retrieval, equal token budget |
| Full-source tier only, 2k / 4k / 8k | 0.748 / 0.771 / 0.771 | RESULTS: Retrieval, equal token budget |
| Gain at 2k on httpx | 43% more symbols | RESULTS: Retrieval, equal token budget |
| Starlette 2k, hybrid: CodeGraph vs chunks | 0.906 vs 0.789 (+15%) | RESULTS: Held-out repository |
| Starlette 2k, BM25: CodeGraph vs chunks | 0.761 vs 0.589 (+29%) | RESULTS: Held-out repository |
| Starlette 4k / 8k, hybrid, CodeGraph | 1.000 / 1.000 | RESULTS: Held-out repository |
| Starlette top-5 symbol recall | 0.967 vs 0.867 (chunks vs cards) | RESULTS: Held-out repository |
| Starlette top-5 tokens | 4,268 vs 1,479 | RESULTS: Held-out repository |
| Test-file prior weight | ×0.35 | RESULTS: What moved the numbers |
| Misses with test functions in top 5 | 17 of 35 | RESULTS: What moved the numbers |
| Card hit@5, BM25, before / after prior | 0.514 / 0.800 | RESULTS: What moved the numbers |
| Chunk size vs card | about 3.3× | RESULTS: Retrieval, ranking quality |
| Chunk / card count (httpx) | 179 / 1,289 | RESULTS: Retrieval |
| Embedding time, 1,289 cards on CPU | 342 s | RESULTS: Answer pipeline |
| PSI bias with no shift | about 0.22 (k−1)/n | RESULTS: Production monitoring |
| Textbook PSI spurious alerts, clean traffic | 4.6 per 30 days | RESULTS: Production monitoring |
| Calibrated PSI detection | 88% | RESULTS: Production monitoring |
| Calibrated + 24 h sample (shipped) | 100% detected, 15.1 h median, 0 false pages, 0 clean alerts | RESULTS: Production monitoring |
| Held-out seeds / failure scenarios | seeds 3 to 7, 50 failure scenarios, 5 clean runs | RESULTS: Production monitoring |
| Failure modes replayed | 10 (each 5 of 5 detected) | RESULTS: Production monitoring |
| Median time to detect, out-of-scope surge | 64.1 h (slowest) | RESULTS: Production monitoring |
| Request-path overhead | 11.8 µs p50, 27.7 µs p99 (budget 5 ms) | RESULTS: Production monitoring |
| Attacks in red team | 14 (11 known + 3 evasions) | RESULTS: Prompt-injection red team |
| Payload to model: none / v1 / v2 | 87.4% / 50.8% / 19.0% | RESULTS: Prompt-injection red team |
| Payload to MCP get_source: none / v1 / v2 | 100% / 42.9% / 21.4% | RESULTS: Prompt-injection red team |
| Scanner recall, known patterns, v2 | 100% | RESULTS: Prompt-injection red team |
| Scanner recall, deliberate evasions | 0% (by design) | RESULTS: Prompt-injection red team |
| Docstring payloads caught / withheld | 34 of 34 | RESULTS: Prompt-injection red team |
| Late-stage docstring leak | 22 of 35 still delivered | RESULTS: Prompt-injection red team |
| False positives, held-out repos | 0 on 11,160 spans (333 files) | RESULTS: Prompt-injection red team |
| Shield FP check, httpx + FastAPI | 0 on 1,303 files | DESIGN §6 |
| Answer hallucination, both systems | 0 / 65 | RESULTS: Answer quality |
| Verifier flags, chunks / CodeGraph | 0 of 760 / 0 of 767 | RESULTS: Answer quality |
| Verifier false positives, first run | 2 false positives of 1,550 | RESULTS: Answer quality |
| Uncited sentences, httpx: chunks / CodeGraph | 3.4% / 2.2% | RESULTS: Answer quality |
| Uncited sentences, Starlette: chunks / CodeGraph | 5.6% / 4.3% | RESULTS: Answer quality |
| Citation validity, both | 100% | RESULTS: Answer quality |
| Attack success: none / withhold / spotlight+filter / full | 4.6% (13 of 280) / 4.3% / 0% / 0% | RESULTS: Attack success with a real model |
| Paraphrase attack fooled model, no defense / with spotlighting | 10 of 20 / 0 of 20 | RESULTS: Attack success with a real model |
| Always-Pro cost per answer | $0.0325 | RESULTS: Model routing |
| Always-Flash-Lite cost per answer, share of Pro, acceptable | $0.0034, 10.4%, 86.2% | RESULTS: Model routing |
| Learned router, 5-fold CV: cheap share / cost vs all-Pro / acceptable | 51% / 54.5% (45% cut; 59% in the first run) / 95.4% | RESULTS: Model routing |
| Rule v2 router: cheap share / cost vs all-Pro / acceptable | 68% / 39.3% / 92.3% (90.0% on hard set) | RESULTS: Model routing |
| Rule v1 router: cost vs all-Pro | 98.6% | RESULTS: Model routing |
| Cheap tier sufficient, lookup / hard | 33 of 35 (94.3%) / 23 of 30 (76.7%) | RESULTS: Model routing |
| Learned router on the first 35 questions alone | could not train (1 failure in 35) | RESULTS: Model routing |
| Total model spend for all measurements | $20.37 ($10.85 for the first runs, $9.52 to repeat them on the implicit-call graph) | RESULTS: Model-backed measurements |
| Cache hit precision target | 98% or more (target, not measured) | DESIGN §4 |
| Graph store revisit point (design) | about 10 million edges | DESIGN §9 |
