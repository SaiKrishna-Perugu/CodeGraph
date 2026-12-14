# CodeGraph-RAG

Code Q&A that answers from the **call graph**, not from text chunks. Tree-sitter parses the repo,
a deterministic resolver builds a caller/callee graph with per-edge confidence labels, and (from
Phase 2) an LLM only explains a verified subgraph, with exact `path:line` citations.

> Design, roadmap, evaluation plan and the routing, observability and security subsystems:
> **[docs/DESIGN.md](docs/DESIGN.md)**

## Status: Phase 1 (deterministic core)

| Works now | Next |
|---|---|
| Tree-sitter Python parsing: symbols, calls, imports (relative, aliased, re-exports, `*`), base classes, local type hints | Hybrid retrieval over symbol cards, naive-chunk baseline |
| Call resolution with confidence labels: `exact` · `import` · `inherited` · `inferred` · `heuristic` | Intent router, graph expansion + token budgeting, grounded answers + verifier |
| Incremental indexing, property-tested to equal a full rebuild | FastAPI service + MCP server |
| Callers / callees / transitive impact analysis (recursive CTE) | Model router (vLLM + frontier), semantic cache, OTel drift monitoring |
| Secret redaction and prompt-injection / Trojan Source scanning at index time | Red-team CLI with SARIF output |
| Runtime-trace evaluator: precision/recall of the graph against executed tests | |

Measured on a laptop: httpx (1,289 symbols) indexes in 0.6 s; FastAPI with its docs and tests
(8,723 symbols, 24,792 call sites) in 4.9 s; a no-op re-index takes 0.02 s / 0.7 s.

## Quickstart

```bash
uv venv && uv pip install -e ".[dev]"      # or: pip install -e ".[dev]"
codegraph index path/to/repo               # index goes to ./.codegraph/graph.db (or $CODEGRAPH_DB)
codegraph find Client.send
codegraph callers Client.send --min-confidence inferred
codegraph callees httpx._client.Client.send
codegraph impact Headers.__init__ --depth 3
codegraph show Client.send                 # numbered source, secrets redacted
codegraph findings                         # secrets + prompt-injection findings
codegraph stats                            # resolution rate by confidence label
```

Example (httpx):

```
$ codegraph callers Client.send --min-confidence inferred
httpx._client.Client.request  httpx/_client.py:825  [exact]
httpx._client.Client.stream  httpx/_client.py:868  [exact]
tests.client.test_client.test_build_request  tests/client/test_client.py:54  [inferred]
...
```

### Measuring graph accuracy

```bash
# EXECUTES the repo's test suite under a profiler: trusted repos only, ideally in a container.
codegraph eval-trace path/to/repo --yes -- -x tests/
```

This prints recall and a precision lower bound for the static graph against the calls observed
at runtime, overall and per confidence label.

## Tests

```bash
pytest -q
```

The suite covers parser edge cases, every resolution strategy, incremental == full rebuild after
edits/deletes/adds, secret and injection detection with false-positive cases taken from real
repos, the CLI, and the runtime-trace evaluator.

## Security posture

* The indexer needs **read-only** access and never executes repository code.
* Secrets are redacted before anything is stored. Findings keep only a masked preview.
* Comments and strings are scanned for indirect prompt injection, bidi controls (Trojan Source)
  and Unicode tag smuggling. Pragmas: `codegraph: ignore-injection` (one span),
  `codegraph: ignore-injection-file` (whole file).
