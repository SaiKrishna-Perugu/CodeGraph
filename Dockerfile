# CodeGraph API image. Build: docker build -t codegraph .
# EMBED=1 adds the local code-embedding stack (fastembed/onnxruntime, model downloaded on first `embed`).
# Dependencies come from uv.lock and the base images are pinned by digest, so a rebuild gives the same result.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ARG EMBED=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never PATH=/app/.venv/bin:$PATH

# git evaluates .gitignore, so ignored files stay out of the index.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-editable --extra server --extra llm --extra gemini --extra otel --extra mcp \
      $(if [ "$EMBED" = "1" ]; then echo "--extra embed"; fi)

# Run as an unprivileged user; the repository is mounted read-only, the index lives in /data.
RUN useradd --create-home --uid 10001 codegraph && mkdir -p /data /repo && chown codegraph /data
USER codegraph
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

# The server listens on all interfaces, so it needs CODEGRAPH_API_KEYS="tenant:key" (or CODEGRAPH_ALLOW_NO_AUTH=1).
CMD ["sh", "-c", "codegraph index /repo --db /data/graph.db && exec codegraph serve --db /data/graph.db --host 0.0.0.0 --port 8000 --telemetry /data/telemetry.db"]
