# Changelog

## 0.1.0 (not released yet)

First release: call-graph index, cited answers, retrieval, routing, monitoring, injection shield, web UI, HTTP API, MCP server and GitHub Action.

Added since the first measurements:

- Implicit calls are edges (label `implicit`): `with x`, `x[k]`, `k in x`, `x.prop`, operators and more, when the receiver's type is known. On httpx, recall against runtime traces rose from 52.2% to 80.2%. Indexes made before this need re-indexing.
- Answers that cite an ID with the wrong letter, such as `[C6]`, are reported as invalid instead of being ignored.
- Answer quality, attack success and routing were measured again on the new graph. The learned router now saves 45% instead of 59% at the same quality; answers and the shield held.

Changes to the HTTP API since it was added:

- It refuses to listen beyond localhost without API keys (`CODEGRAPH_ALLOW_NO_AUTH=1` overrides), and malformed keys stop it instead of switching login off.
- Lookups and the health check no longer wait for a slow model. Up to 4 answers run at once, 16 more wait, then callers get 503.
- Failed model calls return 422, 502, 503 or 504 with a readable message.
- Models without a known price count at the highest listed price. Set your own with `CODEGRAPH_PRICES`. The announced `gemini-3.8-flash` price of 2027-01-01 is included.
- An index from another version is refused with instructions instead of being emptied, and spend records are kept. `/health` returns 503 for an empty index.
- Search picks up a re-index without a restart.

Also: time limits on model calls, a daily model budget in the web UI (`--daily-usd`, default $5), an output filter that is fast on hostile text and covers more ways to write links, and Gemini in the Docker image.
