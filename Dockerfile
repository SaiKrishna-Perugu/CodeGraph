# CodeGraph API image. Build: docker build -t codegraph .
# EMBED=1 adds the local code-embedding stack (fastembed/onnxruntime, model downloaded on first `embed`).
FROM python:3.12-slim

ARG EMBED=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# git evaluates .gitignore, so ignored files stay out of the index.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[server,llm,otel,mcp]" && if [ "$EMBED" = "1" ]; then pip install ".[embed]"; fi

# Run as an unprivileged user; the repository is mounted read-only, the index lives in /data.
RUN useradd --create-home --uid 10001 codegraph && mkdir -p /data && chown codegraph /data
USER codegraph
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

CMD ["sh", "-c", "codegraph index /repo --db /data/graph.db && codegraph serve --db /data/graph.db --host 0.0.0.0 --port 8000 --telemetry /data/telemetry.db"]
