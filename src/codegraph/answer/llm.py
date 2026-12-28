"""Model clients for synthesis.

* `AnthropicLLM`: frontier tier (default `claude-opus-5-5`). Uses the official SDK, server-side
  refusal fallbacks, explicit effort, and prompt caching of the static system prompt.
  Credentials: `ant auth login` or ANTHROPIC_API_KEY (resolved by the SDK).
* `OpenAICompatibleLLM`: self-hosted tier: any OpenAI-compatible server (vLLM, Ollama, llama.cpp)
  serving an open-weight model such as Qwen2.5-Coder. Uses only the standard library.

* `GeminiLLM`: Google Gemini through the official google-genai SDK ("gemini:<model>").

Selected with a spec string: "anthropic", "anthropic:claude-sonnet-5-5", "gemini:<model>",
"openai:qwen2.5-coder:7b@http://localhost:11434/v1", or "none" (extractive, no model).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
# Models that accept the server-side refusal fallback parameter (beta).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


MODEL_TIMEOUT_S = 120.0  # one request to a model provider
RETRY_DEADLINE_S = 60.0  # servers: do not start another retry after this long, somebody is waiting


def interactive(llm: LLM | None) -> LLM | None:
    """Limit how long a model client may keep retrying while a person or an HTTP client waits."""
    if hasattr(llm, "deadline_s"):
        llm.deadline_s = RETRY_DEADLINE_S
    return llm


def describe_failure(exc: Exception) -> tuple[int, str]:
    """(HTTP status, message) for a failed model call. Provider details can name projects or keys: log, do not return."""
    if isinstance(exc, LLMRefusal):
        return 422, "The model declined to answer this question."
    if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__ or isinstance(getattr(exc, "reason", None), TimeoutError):
        return 504, "The model took too long to answer. Try again."
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 429:
        return 503, "The model provider is rate limiting requests. Try again in a minute."
    if status in (401, 403):
        return 502, "The model provider rejected this server's credentials. Check the server configuration."
    return 502, f"The model provider failed ({type(exc).__name__}). Try again; details are in the server log."


class LLMRefusal(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult: ...


def stream_or_complete(llm: LLM, system: str, user: str, on_text: Callable[[str], None] | None) -> LLMResult:
    """Stream text chunks to `on_text` when the client supports it; otherwise a plain completion."""
    if on_text is not None and hasattr(llm, "stream"):
        return llm.stream(system, user, on_text)
    return llm.complete(system, user)


class AnthropicLLM:
    def __init__(self, model: str | None = None, effort: str | None = None) -> None:
        self.model = model or os.environ.get("CODEGRAPH_MODEL", DEFAULT_ANTHROPIC_MODEL)
        # Explicit effort: grounded Q&A over a prepared context does not need deep deliberation.
        self.effort = effort or os.environ.get("CODEGRAPH_EFFORT", "medium")
        self.name = f"anthropic:{self.model}"
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic  # optional dependency: `pip install codegraph-rag[llm]`

            self._client = anthropic.Anthropic(timeout=MODEL_TIMEOUT_S)
        return self._client

    def _request(self, system: str, user: str, max_tokens: int) -> dict:
        return dict(
            model=self.model,
            max_tokens=max_tokens,
            cache_control={"type": "ephemeral"},  # caches the static system prompt prefix
            system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}],
        )

    def stream(self, system: str, user: str, on_text: Callable[[str], None], max_tokens: int = 4000) -> LLMResult:
        t0 = time.perf_counter()
        kwargs = self._request(system, user, max_tokens)
        if self.model in _FALLBACK_MODELS:
            manager = self.client.beta.messages.stream(betas=[_FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            manager = self.client.messages.stream(**kwargs)
        with manager as events:  # leaving the block early (on_text raised) closes the connection
            for text in events.text_stream:
                on_text(text)
            return self._result(events.get_final_message(), t0)

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        t0 = time.perf_counter()
        kwargs = self._request(system, user, max_tokens)
        if self.model in _FALLBACK_MODELS:
            resp = self.client.beta.messages.create(betas=[_FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        return self._result(resp, t0)

    @staticmethod
    def _result(resp, t0: float) -> LLMResult:
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            raise LLMRefusal(f"model declined: {getattr(details, 'category', None)}")
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        return LLMResult(
            text=text,
            model=resp.model,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            seconds=time.perf_counter() - t0,
            extra={"stop_reason": resp.stop_reason, "request_id": getattr(resp, "_request_id", None)},
        )


class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str, api_key: str | None = None, timeout: float = 120.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("CODEGRAPH_OPENAI_COMPAT_KEY", "unused")
        self.timeout = timeout
        self.name = f"openai-compat:{model}"

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        t0 = time.perf_counter()
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - user-configured endpoint
            data = json.loads(r.read())
        usage = data.get("usage") or {}
        return LLMResult(
            text=data["choices"][0]["message"]["content"] or "",
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            seconds=time.perf_counter() - t0,
        )


def get_llm(spec: str | None) -> LLM | None:
    spec = spec if spec is not None else os.environ.get("CODEGRAPH_LLM", "none")
    if not spec or spec == "none":
        return None
    if spec == "anthropic" or spec.startswith("anthropic:"):
        return AnthropicLLM(spec.split(":", 1)[1] if ":" in spec else None)
    if spec == "gemini" or spec.startswith("gemini:"):
        return GeminiLLM(spec.split(":", 1)[1] if ":" in spec else None)
    if spec.startswith("openai:"):
        model, _, base = spec[len("openai:") :].rpartition("@")
        if not model or not base:
            raise ValueError("expected openai:<model>@<base_url>, e.g. openai:qwen2.5-coder:7b@http://localhost:11434/v1")
        return OpenAICompatibleLLM(model, base)
    raise ValueError(f"unknown LLM spec {spec!r}")


# ---- Google Gemini ------------------------------------------------------------------------------
GEMINI_KEY_FILE = "~/.config/codegraph/gemini_api_key"


def load_gemini_key() -> str | None:
    """GEMINI_API_KEY / GOOGLE_API_KEY, else the first line of ~/.config/codegraph/gemini_api_key.

    The file option exists so a key never has to be typed into a shell history or a chat transcript.
    """
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(var):
            return os.environ[var].strip()
    if os.name == "nt":  # a user variable set in Windows Settings, without restarting this process
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    try:
                        value = str(winreg.QueryValueEx(k, var)[0]).strip()
                    except FileNotFoundError:
                        continue
                    if value:
                        return value
        except OSError:
            pass
    for path in (os.path.expanduser(GEMINI_KEY_FILE), os.path.expanduser(GEMINI_KEY_FILE + ".txt")):
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as fh:
                key = fh.readline().strip()
            if key:
                return key
    return None


def gemini_uses_vertex() -> bool:
    """Vertex AI (Google Cloud) instead of the Gemini Developer API.

    True for LLM_PROVIDER=vertex_adc|vertex, GOOGLE_GENAI_USE_VERTEXAI=true, or CODEGRAPH_GEMINI_BACKEND=vertex.
    """
    provider = os.environ.get("CODEGRAPH_GEMINI_BACKEND") or os.environ.get("LLM_PROVIDER") or ""
    return provider.lower() in ("vertex", "vertex_adc", "vertexai") or \
        os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")


def make_gemini_client():
    """A google-genai client for Vertex AI (Application Default Credentials) or the Developer API (key).

    Vertex: credentials come from `gcloud auth application-default login`; GOOGLE_CLOUD_PROJECT is used as
    the quota project (needed for some calls with user credentials) and GOOGLE_CLOUD_LOCATION defaults to
    "global". No API key is involved.
    """
    from google import genai  # optional dependency: `pip install codegraph-rag[gemini]`

    http = {"timeout": int(MODEL_TIMEOUT_S * 1000)}  # milliseconds; the SDK default is no limit
    if gemini_uses_vertex():
        import google.auth

        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise RuntimeError("Vertex AI needs GOOGLE_CLOUD_PROJECT (and `gcloud auth application-default login`)")
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"], quota_project_id=project)
        return genai.Client(vertexai=True, project=project,
                            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"), credentials=creds,
                            http_options=http)
    key = load_gemini_key()
    if not key:
        raise RuntimeError(f"no Gemini key: set GEMINI_API_KEY or put it in {GEMINI_KEY_FILE} "
                           "(or set LLM_PROVIDER=vertex_adc to use Google Cloud credentials)")
    return genai.Client(api_key=key, http_options=http)


def load_dotenv(path: str = ".env") -> list[str]:
    """Load KEY=VALUE lines from a .env file into os.environ without overriding existing variables.

    Returns the names loaded (never the values). Comments, blank lines and `export ` prefixes are handled.
    """
    if not os.path.isfile(path):
        return []
    loaded = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
            if not m or line.lstrip().startswith("#"):
                continue
            name, value = m.group(1), m.group(2)
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if name not in os.environ:
                os.environ[name] = value
                loaded.append(name)
    return loaded


_RETRYABLE = (429, 500, 502, 503, 504)


def _wait_before_retry(attempt: int, started: float, deadline_s: float | None) -> bool:
    """Back off before the next attempt. False when that would pass the deadline: give up now."""
    wait = min(60.0, 2.0**attempt + 1.0)
    if deadline_s is not None and time.perf_counter() - started + wait > deadline_s:
        return False
    time.sleep(wait)
    return True


class GeminiLLM:
    """Gemini via the official google-genai SDK. Retries 429/5xx with exponential backoff."""

    def __init__(self, model: str | None = None, max_retries: int = 8, temperature: float | None = None) -> None:
        self.model = model or os.environ.get("CODEGRAPH_GEMINI_MODEL")
        if not self.model:
            raise ValueError("choose a Gemini model: gemini:<model> or $CODEGRAPH_GEMINI_MODEL (see `codegraph models`)")
        self.name = f"gemini:{self.model}"
        self.max_retries = max_retries
        self.temperature = temperature
        self.deadline_s: float | None = None  # interactive callers stop retrying after this long
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = make_gemini_client()
        return self._client

    def _config(self, system: str, max_tokens: int):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system,
            # Thinking tokens share the output budget on thinking models: leave room for both.
            max_output_tokens=max(max_tokens, 8192),
            **({"temperature": self.temperature} if self.temperature is not None else {}),
        )

    def stream(self, system: str, user: str, on_text: Callable[[str], None], max_tokens: int = 4000) -> LLMResult:
        from google.genai import errors

        config = self._config(system, max_tokens)
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            parts: list[str] = []
            finish, usage = "", None
            try:
                chunks = self.client.models.generate_content_stream(model=self.model, contents=user, config=config)
                for chunk in chunks:
                    cand = (chunk.candidates or [None])[0]
                    finish = str(getattr(cand, "finish_reason", "") or "") or finish
                    usage = chunk.usage_metadata or usage  # cumulative: the last chunk has the totals
                    if chunk.text:
                        parts.append(chunk.text)
                        on_text(chunk.text)
                break
            except errors.APIError as exc:
                # Once text has been shown, a retry would restart the answer: surface the error instead.
                if parts or exc.code not in _RETRYABLE or attempt == self.max_retries:
                    raise
                if not _wait_before_retry(attempt, t0, self.deadline_s):
                    raise
        return self._result("".join(parts), finish, usage, t0)

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        from google.genai import errors

        config = self._config(system, max_tokens)
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=user, config=config)
                break
            except errors.APIError as exc:
                if exc.code not in _RETRYABLE or attempt == self.max_retries:
                    raise
                if not _wait_before_retry(attempt, t0, self.deadline_s):
                    raise
        cand = (resp.candidates or [None])[0]
        finish = str(getattr(cand, "finish_reason", "") or "")
        return self._result(resp.text or "", finish, resp.usage_metadata, t0)

    def _result(self, text: str, finish: str, u, t0: float) -> LLMResult:
        if not text and any(s in finish for s in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII")):
            raise LLMRefusal(f"Gemini blocked the response ({finish})")
        out_tokens = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return LLMResult(
            text=text,
            model=self.model,
            input_tokens=getattr(u, "prompt_token_count", 0) or 0,
            output_tokens=out_tokens,
            cache_read_tokens=getattr(u, "cached_content_token_count", 0) or 0,
            seconds=time.perf_counter() - t0,
            extra={"finish_reason": finish},
        )


# ---- response cache for evaluation runs -------------------------------------------------------------
_VOLATILE = re.compile(r'boundary="[0-9a-f]{12}"|cg-canary-[0-9a-f]{16}')


class CachedLLM:
    """Disk cache of completions, so an interrupted or repeated evaluation never pays twice.

    Per-request randomness that does not change the task (the spotlight boundary, the prompt canary)
    is normalized out of the cache key; everything else must match exactly.
    """

    def __init__(self, llm: LLM, path: str) -> None:
        import sqlite3

        self.llm, self.name = llm, llm.name
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, model TEXT, text TEXT, "
            "input_tokens INTEGER, output_tokens INTEGER, seconds REAL)"
        )
        self.hits = self.misses = 0

    def _key(self, system: str, user: str, max_tokens: int) -> str:
        import hashlib

        norm = _VOLATILE.sub("<volatile>", f"{self.llm.name}\x00{system}\x00{user}\x00{max_tokens}")
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        key = self._key(system, user, max_tokens)
        row = self.conn.execute(
            "SELECT model, text, input_tokens, output_tokens, seconds FROM completions WHERE key = ?", (key,)
        ).fetchone()
        if row:
            self.hits += 1
            return LLMResult(row[1], row[0], row[2], row[3], 0, row[4], {"cached": True})
        self.misses += 1
        r = self.llm.complete(system, user, max_tokens)
        self.conn.execute("INSERT OR REPLACE INTO completions VALUES (?, ?, ?, ?, ?, ?)",
                          (key, r.model, r.text, r.input_tokens, r.output_tokens, r.seconds))
        self.conn.commit()
        return r
