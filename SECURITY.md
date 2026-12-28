# Security policy

**Report a vulnerability** privately with [GitHub's report form](https://github.com/SaiKrishna-Perugu/CodeGraph/security/advisories/new). Please do not open a public issue for it.
Fixes go into the latest release; older releases are not patched.

## What to know before you deploy

- **Web UI (`codegraph ui`)**: for the person at the machine only. It can read local folders and clone repositories, and it answers only on localhost. Do not put it behind a public proxy.
- **HTTP API (`codegraph serve`)**: needs `CODEGRAPH_API_KEYS="tenant:key"` when it listens beyond localhost. Every key can read all indexed code. Put it behind HTTPS.
- **Spend cap**: `CODEGRAPH_DAILY_USD` is checked before each answer. Answers already running when the cap is reached still finish. It is stored in the index database, so keep that on a persistent disk if the cap must survive restarts, and set a budget alert at your model provider too.
- **Prompt injection**: indexed code is untrusted input. The shield lowers the risk and does not remove it; measured results are in [docs/RESULTS.md](docs/RESULTS.md).
