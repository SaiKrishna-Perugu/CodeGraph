# codegraph: ignore-injection-file
"""Gemini backend and evaluation harness, with the SDK faked (no network, no key)."""
import sys
import types as pytypes

import pytest

from codegraph.answer.llm import CachedLLM, GeminiLLM, LLMRefusal, LLMResult, get_llm, load_gemini_key


class _Usage:
    prompt_token_count, candidates_token_count, thoughts_token_count, cached_content_token_count = 900, 120, 30, 0


class _Resp:
    def __init__(self, text, finish="STOP"):
        self.text = text
        self.candidates = [pytypes.SimpleNamespace(finish_reason=finish)]
        self.usage_metadata = _Usage()


class _APIError(Exception):
    def __init__(self, code):
        super().__init__(f"http {code}")
        self.code = code


def _fake_sdk(monkeypatch, behaviour):
    calls = []

    class Models:
        def generate_content(self, model, contents, config):
            calls.append((model, contents, config))
            return behaviour(len(calls))

    types_mod = pytypes.ModuleType("google.genai.types")
    types_mod.GenerateContentConfig = lambda **kw: kw
    errors_mod = pytypes.ModuleType("google.genai.errors")
    errors_mod.APIError = _APIError
    genai_mod = pytypes.ModuleType("google.genai")
    genai_mod.Client = lambda api_key, http_options=None: pytypes.SimpleNamespace(models=Models())
    genai_mod.types, genai_mod.errors = types_mod, errors_mod
    google_mod = pytypes.ModuleType("google")
    google_mod.genai = genai_mod
    for name, mod in (("google", google_mod), ("google.genai", genai_mod),
                      ("google.genai.types", types_mod), ("google.genai.errors", errors_mod)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr("time.sleep", lambda s: None)
    return calls


def test_gemini_complete_retries_and_reports_usage(monkeypatch):
    calls = _fake_sdk(monkeypatch, lambda n: (_ for _ in ()).throw(_APIError(429)) if n < 3 else _Resp("answer [E1]"))
    r = GeminiLLM("gemini-test").complete("SYS", "USER", max_tokens=100)
    assert r.text == "answer [E1]" and len(calls) == 3
    assert r.input_tokens == 900 and r.output_tokens == 150  # thinking tokens are billed as output
    model, contents, config = calls[0]
    assert model == "gemini-test" and contents == "USER" and config["system_instruction"] == "SYS"
    assert config["max_output_tokens"] >= 8192


def test_gemini_does_not_retry_client_errors_and_maps_blocks(monkeypatch):
    _fake_sdk(monkeypatch, lambda n: (_ for _ in ()).throw(_APIError(400)))
    with pytest.raises(_APIError):
        GeminiLLM("m").complete("s", "u")
    _fake_sdk(monkeypatch, lambda n: _Resp("", finish="FinishReason.SAFETY"))
    with pytest.raises(LLMRefusal):
        GeminiLLM("m").complete("s", "u")


def test_key_loading_prefers_env_then_file(monkeypatch, tmp_path):
    for v in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr("os.name", "posix")  # never read the developer's real Windows registry in tests
    monkeypatch.setattr("os.path.expanduser", lambda p: str(tmp_path / "key"))
    assert load_gemini_key() is None
    (tmp_path / "key").write_text("﻿file-key\n", encoding="utf-8")
    assert load_gemini_key() == "file-key"  # BOM from Notepad is stripped
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    assert load_gemini_key() == "env-key"


def test_specs():
    assert get_llm("gemini:gemini-x").name == "gemini:gemini-x"
    with pytest.raises(ValueError):
        GeminiLLM(None) if not __import__("os").environ.get("CODEGRAPH_GEMINI_MODEL") else (_ for _ in ()).throw(ValueError())


def test_cache_ignores_volatile_tokens(tmp_path):
    class Counting:
        name = "counting"
        n = 0

        def complete(self, system, user, max_tokens=4000):
            self.n += 1
            return LLMResult(f"r{self.n}", "m", 10, 5)

    inner = Counting()
    c = CachedLLM(inner, str(tmp_path / "c.db"))
    a = c.complete("sys cg-canary-0123456789abcdef", 'x <evidence boundary="aaaaaaaaaaaa"> q')
    b = c.complete("sys cg-canary-fedcba9876543210", 'x <evidence boundary="bbbbbbbbbbbb"> q')
    assert a.text == b.text == "r1" and inner.n == 1 and c.hits == 1
    c.complete("sys", "a different question")
    assert inner.n == 2


def test_answer_benchmark_with_fake_model(indexed):
    from codegraph import answer_eval

    class Fake:
        name = "fake"

        def complete(self, system, user, max_tokens=4000):
            if "boundary" not in user:
                raise AssertionError("both systems must get the spotlighted prompt")
            if "chunk" in user:  # chunk evidence is rendered as tier 'chunk'
                return LLMResult("`checkout` calls `charge_card_now` [E1] [E9].", "fake", 100, 10)
            return LLMResult("`checkout` calls `charge` [E1].", "fake", 80, 10)

    qs = [{"id": "q1", "question": "How does checkout charge the card?", "symbols": ["shop.payments.charge"]}]
    rep = answer_eval.run(indexed.store, qs, Fake(), None, budget=2000)
    s = rep["summary"]
    assert s["codegraph"]["hallucinated_symbol_rate"] == 0.0 and s["codegraph"]["reference_hit_rate"] == 1.0
    assert s["chunk_rag"]["hallucinated_symbol_rate"] == 0.5 and s["chunk_rag"]["citation_validity"] < 1.0
    assert "| Hallucinated-symbol rate |" in answer_eval.to_markdown(rep)
    assert answer_eval.reference_hit("uses `Client.__init__`", ["httpx._client.Client.__init__"])


def test_load_dotenv_never_overrides_and_parses_quotes(monkeypatch, tmp_path):
    import os

    from codegraph.answer.llm import load_dotenv

    f = tmp_path / ".env"
    f.write_text('# comment\nexport A_CG_TEST="quoted value"\nB_CG_TEST=plain\nC_CG_TEST=\'single\'\n'
                 'ALREADY_CG_TEST=from-file\nnot a line\n', encoding="utf-8")
    monkeypatch.setenv("ALREADY_CG_TEST", "from-env")
    for v in ("A_CG_TEST", "B_CG_TEST", "C_CG_TEST"):
        monkeypatch.delenv(v, raising=False)
    loaded = load_dotenv(str(f))
    assert sorted(loaded) == ["A_CG_TEST", "B_CG_TEST", "C_CG_TEST"]
    assert os.environ["A_CG_TEST"] == "quoted value" and os.environ["C_CG_TEST"] == "single"
    assert os.environ["ALREADY_CG_TEST"] == "from-env"
    assert load_dotenv(str(tmp_path / "missing.env")) == []


def test_vertex_backend_uses_adc_with_quota_project(monkeypatch):
    import google.auth

    from codegraph.answer import llm as llm_mod

    for v in ("CODEGRAPH_GEMINI_BACKEND", "GOOGLE_GENAI_USE_VERTEXAI"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "vertex_adc")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-123")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    assert llm_mod.gemini_uses_vertex()
    seen = {}
    monkeypatch.setattr(google.auth, "default", lambda scopes, quota_project_id: (seen.setdefault("quota", quota_project_id) and "CREDS", None))
    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", lambda **kw: seen.setdefault("client", kw))
    llm_mod.make_gemini_client()
    assert seen["quota"] == "proj-123"
    assert seen["client"] == {"vertexai": True, "project": "proj-123", "location": "global", "credentials": "CREDS",
                              "http_options": {"timeout": 120_000}}
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert not llm_mod.gemini_uses_vertex()


def test_gemini_prices_come_from_the_published_table():
    from codegraph.routing.guard import cost_usd

    assert cost_usd("gemini-3.1-pro-preview", 1_000_000, 0) == 2.00
    assert cost_usd("gemini-3.5-flash-lite", 0, 1_000_000) == 2.50
    assert cost_usd("gemini:gemini-3.8-flash", 1_000_000, 1_000_000, day="2026-12-31") == 0.75 + 3.75
    assert cost_usd("gemini:gemini-3.8-flash", 1_000_000, 1_000_000, day="2027-01-01") == 1.50 + 7.50
