"""Model clients for synthesis.

* `AnthropicLLM`: frontier tier (default `claude-opus-5-5`). Uses the official SDK, server-side
  refusal fallbacks, explicit effort, and prompt caching of the static system prompt.
  Credentials: `ant auth login` or ANTHROPIC_API_KEY (resolved by the SDK).
* `OpenAICompatibleLLM`: self-hosted tier: any OpenAI-compatible server (vLLM, Ollama, llama.cpp)
  serving an open-weight model such as Qwen2.5-Coder. Uses only the standard library.

Selected with a spec string: "anthropic", "anthropic:claude-sonnet-5-5",
"openai:qwen2.5-coder:7b@http://localhost:11434/v1", or "none" (extractive, no model).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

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


class LLMRefusal(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult: ...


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

            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> LLMResult:
        t0 = time.perf_counter()
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            cache_control={"type": "ephemeral"},  # caches the static system prompt prefix
            system=system,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}],
        )
        if self.model in _FALLBACK_MODELS:
            resp = self.client.beta.messages.create(betas=[_FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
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
    if spec.startswith("openai:"):
        model, _, base = spec[len("openai:") :].rpartition("@")
        if not model or not base:
            raise ValueError("expected openai:<model>@<base_url>, e.g. openai:qwen2.5-coder:7b@http://localhost:11434/v1")
        return OpenAICompatibleLLM(model, base)
    raise ValueError(f"unknown LLM spec {spec!r}")
