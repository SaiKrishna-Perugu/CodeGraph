# CodeGraph-RAG

[![ci](https://github.com/SaiKrishna-Perugu/CodeGraph/actions/workflows/ci.yml/badge.svg)](https://github.com/SaiKrishna-Perugu/CodeGraph/actions/workflows/ci.yml) [![codegraph-scan](https://github.com/SaiKrishna-Perugu/CodeGraph/actions/workflows/codegraph-scan.yml/badge.svg)](https://github.com/SaiKrishna-Perugu/CodeGraph/actions/workflows/codegraph-scan.yml)

Code Q&A that answers from the **call graph**, not from text chunks. Tree-sitter parses the repo,
a deterministic resolver builds a caller/callee graph with per-edge confidence labels, hybrid
retrieval finds the relevant symbols, graph expansion pulls in their neighbours, and an LLM only
explains that verified subgraph, with `[E#]` evidence citations that map to `path:line`. A
deterministic verifier checks every symbol the answer names.

> Design, roadmap, evaluation plan and the routing, observability and security subsystems:
> **[docs/DESIGN.md](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/DESIGN.md)** · Benchmark results: **[docs/RESULTS.md](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/RESULTS.md)**

## Status

| Phase | What works |
|---|---|
| 1 · Deterministic core | Tree-sitter parsing; call resolution with confidence labels (`exact` · `import` · `inherited` · `inferred` · `implicit` · `heuristic`), including implicit calls (`with x`, `x[k]`, `x.prop`); incremental indexing property-tested to equal a full rebuild; callers / callees / impact; secret redaction and prompt-injection / Trojan Source scanning; runtime-trace evaluator |
| 2 · Retrieval and answers | Symbol cards; BM25 over identifier tokens + code embeddings (`jina-embeddings-v2-base-code`, CPU) fused with RRF; naive-chunk baseline and labelled benchmark; intent router (structural questions answered from the graph, no LLM); personalized-PageRank graph expansion; tiered token-budget packing; grounded synthesis (Claude or any OpenAI-compatible local server) with spotlighted evidence; hallucinated-symbol verifier with one regeneration; read-only **MCP server** |
| 3 · Routing | Semantic answer cache with **structural invalidation** (evicted when a cited file changes); rule and learned (logistic) tier routers using evidence-pack features; label generation + Pareto threshold selection; per-tenant rate limits and daily spend caps; per-tier circuit breakers with failover. Measured with Gemini below |
| 4 · Monitoring | Telemetry per answer (async, PII-redacted, OpenTelemetry GenAI spans); label-free quality signals from the verifier; calibrated query-drift detection; triage that pages on regressions but only *informs* on benign topic shifts; webhook alerts. Held-out replay: 50/50 failures detected, 0 false pages, 12 µs overhead |
| 5 · Red team | 14-attack indirect-injection suite planted into a copy of a repo; measures what reaches the model and MCP clients with the shield off/on (and attack success with `--llm`); output filter for exfiltration links; system-prompt canary; `codegraph scan` → SARIF; reusable GitHub Action. httpx: delivery 87% → 19%, 0 false positives on 11k held-out spans |
| 6 · Packaging | FastAPI service (API keys → tenants, spend caps, OpenTelemetry), Dockerfile + Compose with Jaeger, CI that builds the image and smoke-tests it; held-out retrieval benchmark on Starlette |
| Measured with Gemini | Answers: 0 invented symbols in 65 questions (CodeGraph and chunk RAG tied); red team: attack success 4.6% → 0% with the shield (280 cases per setting); routing: a learned router cuts cost 45% at 95.4% acceptable answers (65 questions incl. 30 hard ones; an earlier run gave 59%). Total spend $20.37 ([details](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/RESULTS.md#model-backed-measurements-gemini-on-vertex-ai)) |
| Graph accuracy | Runtime traces of httpx's test suite (2,971 real edges): precision ≥ 95.2%, recall 80.2% (52.2% before implicit calls were modelled) ([details](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/RESULTS.md#graph-accuracy-against-runtime-traces-httpx)) |
| Web UI | `codegraph ui`: add projects by folder path or Git URL; Ask, Explore, Security and Overview in the browser |
| Next | PyPI publish; subclass overrides of `self.` calls as edges |

## Web UI

```bash
codegraph ui          # opens http://127.0.0.1:8000
```

Add a project by **local folder path** or **Git repository URL** (optional branch). CodeGraph clones it
(shallow), indexes it in the background with live progress, and gives you:

| Tab | What you can do |
|---|---|
| **Ask** | Who calls / what calls / what breaks / how does X work, with clickable `file:line` citations, the evidence sent to the model, and a verification badge. Model answers appear as they are written, and **Stop** ends them. Pick "No model" or any configured model (Gemini via `.env`, Claude via `ANTHROPIC_API_KEY`). |
| **Explore** | Search symbols and see each one on a **call map**: callers come in on the left, callees go out on the right, dashed lines are best guesses. Click a stop to move there, or open the source, callers, callees and impact. |
| **Security** | Secrets and prompt-injection text found at index time (values masked). |
| **Overview** | Files, symbols, call sites and how each call site was resolved. |

For a local folder you first see a **preview**: Python files per folder, what is skipped and why, and checkboxes
to leave folders out. Nothing is stored until you confirm, and your choices are kept when you re-index.
CodeGraph follows your **`.gitignore`** (also in the CLI and the repository scan) and only ever opens `.py`
files, so `.env` files and logs are never read.

**Re-index** picks up changes: for Git projects it fetches the latest commit, for folders it re-parses only
changed files. Projects, indexes and clones live in `~/.codegraph` (set `CODEGRAPH_HOME` to move them);
removing a folder project deletes only its index, never your files.

![Explore: the call map of Client.send in httpx](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/images/ui-explore.png?raw=true)

<details><summary>More screenshots</summary>

![Ask: impact analysis answered from the call graph](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/images/ui-ask.png?raw=true)
![Overview: index statistics and call resolution](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/docs/images/ui-overview.png?raw=true)

</details>

**Live updates** use Server-Sent Events, with no polling and no extra dependency:

| Stream | Events |
|---|---|
| `GET /api/events` | `projects`: the project list, sent on every status change and while files are parsed |
| `POST /api/projects/{id}/ask/stream` | `stage`, `evidence`, `draft`, then one `answer` or `error` |

A `draft` is unverified, and the page says so. The output filter runs on every draft and holds back unfinished
words, links and images, so text that the final filter would remove is not shown first. When the answer is complete its code
names are checked and it replaces the draft. Closing the stream also stops the model call.

**Security of the UI.** It binds to `127.0.0.1` and refuses requests addressed to other host names (DNS
rebinding) or sent without its own header (cross-site requests). Git URLs must be `https://` or `git@`, and
git runs with the `file` and `ext` transports disabled and prompts off. Repository text is rendered as text,
never HTML, under a strict Content-Security-Policy. The model list is fixed on the server.

## Run it with Docker (one command)

```bash
REPO=/path/to/any/python/repo docker compose up --build
curl "http://localhost:8000/v1/symbols/Client.send/callers"          # who calls it, with path:line
curl -X POST localhost:8000/v1/ask -H 'content-type: application/json' \
     -d '{"question": "What breaks if I change Headers.__init__?"}'
open http://localhost:16686                                          # traces in Jaeger (service "codegraph")
```

The repository is mounted read-only; the index lives in a volume. Compose publishes the ports on this
computer only. Set `CODEGRAPH_LLM=anthropic` and `ANTHROPIC_API_KEY` (or `CODEGRAPH_LLM=gemini:<model>` and
`GEMINI_API_KEY`) for synthesized answers. API docs are served at `/docs`.

**Before others can reach it**, set `CODEGRAPH_API_KEYS="team:key"`: outside localhost the server does not
start without keys. `CODEGRAPH_DAILY_USD` caps model spend per team, and `CODEGRAPH_PRICES="model=in/out"`
(USD per million tokens) adds prices for models CodeGraph does not know. See [SECURITY.md](https://github.com/SaiKrishna-Perugu/CodeGraph/blob/main/SECURITY.md).

**Google Cloud Run:** `PROJECT=<project-id> bash deploy/cloudrun.sh` builds the image with the sample repository
in [`examples/sample-shop`](https://github.com/SaiKrishna-Perugu/CodeGraph/tree/main/examples/sample-shop) and deploys it as a private service that scales to zero.

| Endpoint | What it returns |
|---|---|
| `GET /v1/symbols?name=` | Matching symbols with citations |
| `GET /v1/symbols/{name}/callers` · `/callees` | Call sites with `path:line` and edge confidence |
| `GET /v1/symbols/{name}/impact?depth=3` | Transitive callers, nearest first |
| `GET /v1/symbols/{name}/source` | Numbered source (secrets redacted, injections withheld) |
| `GET /v1/search?q=` | Hybrid symbol search |
| `POST /v1/ask` | Answer + evidence + verification + routing + timings |

## Quickstart

```bash
uv venv && uv pip install -e ".[all]"      # or: pip install -e ".[all]"
export CODEGRAPH_DB=$PWD/.codegraph/httpx.db

codegraph index path/to/repo               # parse + graph + cards (incremental on re-run)
codegraph embed                            # code embeddings for symbol cards (first run downloads ~600 MB)

codegraph ask "Who calls Client.send?"                       # graph route: instant, no LLM
codegraph ask "What breaks if I change Headers.__init__?"     # impact analysis, grouped by depth
codegraph ask "How are proxy environment variables applied?"  # retrieval + graph expansion (extractive)
codegraph ask "How are proxy environment variables applied?" --llm anthropic   # synthesized + verified
codegraph search "multipart boundary"
codegraph callers Client.send --min-confidence inferred
codegraph impact Headers.__init__ --depth 3
codegraph show Client.send                 # numbered source, secrets redacted, injections withheld
codegraph findings                         # secrets + prompt-injection findings
```

### LLM backends

| `--llm` | What it uses |
|---|---|
| `none` (default) | Extractive answer: ranked, cited evidence. No model calls. |
| `anthropic` | `claude-opus-5-5` (override with `anthropic:<model>` or `$CODEGRAPH_MODEL`). Sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`. |
| `gemini:<model>` | Google Gemini via the official `google-genai` SDK. Either a Gemini Developer API key (`GEMINI_API_KEY`), or **Vertex AI** with your Google Cloud login: `LLM_PROVIDER=vertex_adc`, `GOOGLE_CLOUD_PROJECT`, optional `GOOGLE_CLOUD_LOCATION` (default `global`), after `gcloud auth application-default login`. `codegraph models` lists what you can call. |
| `openai:<model>@<url>` | Any OpenAI-compatible server, e.g. `openai:qwen2.5-coder:7b@http://localhost:11434/v1` (Ollama) or a vLLM endpoint. Keeps proprietary code on your machine. |

Settings can live in a gitignored `.env` in the folder you run `codegraph` from (it never overrides
variables already set), for example:

```dotenv
LLM_PROVIDER=vertex_adc
GOOGLE_CLOUD_PROJECT=my-project
GOOGLE_CLOUD_LOCATION=global
```

`--json` prints the full record: evidence pack, verification (hallucinated-symbol rate, citation
validity), token usage, per-stage timings and routing.

### Routing between a local and a frontier model

```bash
codegraph ask "Where is the netrc file read?" --cache \
  --local "openai:qwen2.5-coder:7b@http://localhost:11434/v1" --frontier anthropic \
  --router rule --tenant acme --daily-usd 5

# Train the learned router from your own questions (runs both tiers + a judge: real model cost)
codegraph route-labels questions.txt --local "openai:qwen2.5-coder:7b@http://localhost:11434/v1" --out labels.jsonl
codegraph route-train labels.jsonl --out router.json --min-quality 0.95
codegraph ask "..." --local ... --frontier anthropic --router router.json
```

### Monitoring

```bash
codegraph ask "..." --telemetry .codegraph/telemetry.db --otel console   # record events / emit spans
codegraph observe report --telemetry .codegraph/telemetry.db --webhook https://hooks.example/alerts
codegraph observe simulate --ablation        # 30-day replays with 10 injected failure modes
codegraph observe overhead                   # request-path cost of telemetry
```

### Security scanning and red-teaming

```bash
codegraph scan . --exclude "tests/*" --exclude "examples/*" --sarif codegraph.sarif --fail-on injection   # CI gate, no model needed
codegraph redteam path/to/repo --questions bench/httpx_questions.json             # copies the repo; never modifies it
```

In GitHub Actions (uploads findings to code scanning):

```yaml
permissions: { contents: read, security-events: write }
steps:
  - uses: actions/checkout@v4
  - uses: SaiKrishna-Perugu/CodeGraph@main
    with: { exclude: "tests/*", fail-on: injection }
```

### Use it from Claude Code (MCP)

```bash
claude mcp add codegraph -- codegraph mcp --db /absolute/path/to/graph.db
```

Tools (all read-only): `find_symbol`, `get_callers`, `get_callees`, `impact_analysis`,
`get_source`, `search_code`, `ask_codebase` (returns a cited evidence pack; the agent's own model
does the synthesis). Every excerpt is secret-redacted and has suspected prompt-injection lines
withheld.

### Benchmarks

```bash
codegraph bench-retrieval bench/httpx_questions.json      # symbol cards + graph vs naive chunk RAG

# Graph accuracy against runtime ground truth. EXECUTES the repo's tests: trusted repos only, in a container.
codegraph eval-trace path/to/repo --yes -- -x tests/
```

## Tests

```bash
pytest -q
```

The suite covers parser edge cases, every resolution strategy, incremental == full rebuild,
secret and injection detection (with false-positive cases from real repos), retrieval and
embedding caching, intent routing, graph expansion and budget packing, the verifier, the full
answer pipeline with a fake LLM (spotlighting, regeneration), the MCP server, and the CLI.

## Security posture

* The indexer needs **read-only** access and never executes repository code.
* Secrets are redacted before anything is stored, embedded or sent to a model.
* Comments and strings are scanned for indirect prompt injection, bidi controls (Trojan Source)
  and Unicode tag smuggling. Flagged lines are **withheld** from retrieval cards, evidence packs,
  MCP output and the chunk baseline alike. Pragmas: `codegraph: ignore-injection` (one span),
  `codegraph: ignore-injection-file` (whole file).
* Evidence is sent to the model inside a per-request random boundary and marked as data, not
  instructions.
