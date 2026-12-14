import numpy as np
import pytest

from codegraph.answer.pipeline import CodeGraphQA
from codegraph.observe.drift import DriftConfig, DriftMonitor, kmeans, mmd2, psi, window_metrics
from codegraph.observe.events import TelemetryEvent, event_from_answer, redact_query
from codegraph.observe.simulate import EXPECTED, generate, run_scenario
from codegraph.observe.sink import OTelEmitter, TelemetrySink, load_events
from codegraph.retrieval.embed import HashEmbedder

from conftest import FAKE_KEY


def test_queries_are_redacted_before_storage():
    q = f"Why does login fail for jane.doe@example.com from 10.0.0.12 with key {FAKE_KEY} call +1 (415) 555-0100?"
    r = redact_query(q)
    for leaked in ("jane.doe@example.com", "10.0.0.12", FAKE_KEY, "555-0100"):
        assert leaked not in r
    assert "[EMAIL]" in r and "[IP]" in r and "[REDACTED:anthropic-api-key]" in r and "[PHONE]" in r


def test_event_from_real_answer_counts_withheld_spans(indexed):
    ans = CodeGraphQA(indexed.store, None, None).ask("gateway amount charge")
    e = event_from_answer(ans, index_age_s=120)
    assert e.route == "extractive" and e.verified is True and e.identifiers > 0
    assert e.withheld_spans >= 1  # _gateway's injected comment was withheld from the evidence
    assert e.index_age_s == 120 and e.latency_s > 0


def test_sink_is_async_batched_and_prunable(tmp_path):
    sink = TelemetrySink(tmp_path / "t.db", HashEmbedder(256))
    for i in range(150):
        sink.record(TelemetryEvent(1000.0 + i, f"question {i % 7}", "llm", "explain", identifiers=3, verified=True))
    sink.flush()
    events, vecs = load_events(tmp_path / "t.db")
    assert len(events) == 150 and vecs.shape == (150, 256)
    assert events[0].verified is True and isinstance(events[0].identifiers, int)
    assert sink.prune(retention_days=1, now=1000.0 + 86400 + 100) == 100
    sink.close()
    assert len(load_events(tmp_path / "t.db")[0]) == 50


def test_pipeline_records_one_event_per_answer(indexed, tmp_path):
    sink = TelemetrySink(tmp_path / "t.db")
    qa = CodeGraphQA(indexed.store, None, None, telemetry=sink)
    qa.ask("Who calls `persist`?")
    qa.ask("How does checkout charge the card?")
    sink.close()
    events, vecs = load_events(tmp_path / "t.db")
    assert [e.route for e in events] == ["graph", "extractive"] and vecs is None


def test_otel_span_uses_genai_conventions():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    OTelEmitter(provider.get_tracer("t")).emit(TelemetryEvent(
        2000.0, "q", "llm", "explain", model="claude-opus-5-5", tier="frontier", verified=True,
        identifiers=5, unknown_identifiers=1, input_tokens=900, output_tokens=120, latency_s=2.5,
    ))
    (span,) = exporter.get_finished_spans()
    a = span.attributes
    assert span.name == "codegraph.ask"
    assert a["gen_ai.provider.name"] == "anthropic" and a["gen_ai.usage.input_tokens"] == 900
    assert a["codegraph.unknown_identifiers"] == 1 and a["codegraph.tier"] == "frontier"
    assert (span.end_time - span.start_time) / 1e9 == pytest.approx(2.5)


def test_statistics():
    h = np.array([10.0, 20, 30, 40])
    assert psi(h, h) == pytest.approx(0.0, abs=1e-9)
    assert psi(h, h[::-1]) > 0.25
    x = np.random.default_rng(0).normal(size=(200, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert kmeans(x, 5).shape == (5, 8)
    assert mmd2(x[:100], x[100:]) < mmd2(x[:100], x[:100] + 1.0)


def test_window_metrics():
    evs = [TelemetryEvent(0, "q", "llm", "explain", tier="frontier", identifiers=10, unknown_identifiers=1,
                          citations=4, invalid_citations=1, sentences=5, uncited_sentences=1, verified=False, latency_s=1),
           TelemetryEvent(1, "q", "cache", "explain", cache_hit=True, latency_s=0.1)]
    m = window_metrics(evs)
    assert m["hallucinated_symbol_rate"] == 0.1 and m["invalid_citation_rate"] == 0.25
    assert m["cache_hit_rate"] == 0.5 and m["frontier_share"] == 1.0 and m["verifier_fail_rate"] == 1.0


def test_clean_traffic_stays_quiet():
    result, alerts = run_scenario(None, seed=11)
    assert alerts == [] and result.false_pages == 0


@pytest.mark.parametrize("mode", ["weaker_model", "benign_topic_shift", "injection_repo"])
def test_failures_are_detected_and_triaged(mode):
    result, alerts = run_scenario(mode, seed=12)
    assert result.detected, (mode, [(a.severity, a.kind) for a in alerts])
    assert result.first_alert in {f"{s}:{k}" for s, k in EXPECTED[mode]}
    assert result.false_pages == 0  # for the benign shift this includes "never paged after onset"


def test_simulation_is_deterministic_per_seed():
    a, _, onset_a = generate("weaker_model", days=3, onset_day=1, seed=5)
    b, _, onset_b = generate("weaker_model", days=3, onset_day=1, seed=5)
    assert onset_a == onset_b and [e.ts for e in a] == [e.ts for e in b]


def test_report_cli(tmp_path):
    from typer.testing import CliRunner

    from codegraph.cli import app

    events, texts, _ = generate("prompt_regression", seed=13)
    sink = TelemetrySink(tmp_path / "t.db", HashEmbedder())
    for e in events:
        sink.record(e)
    sink.close()
    r = CliRunner().invoke(app, ["observe", "report", "--telemetry", str(tmp_path / "t.db")])
    assert r.exit_code == 0, r.output
    assert "PAGE" in r.output and "regression" in r.output


def test_monitor_handles_empty_and_tiny_inputs():
    assert DriftMonitor().analyze([]) == ([], [])
    reports, alerts = DriftMonitor(DriftConfig(reference_days=0.1)).analyze(
        [TelemetryEvent(float(i), "q", "graph", "callers") for i in range(5)]
    )
    assert alerts == []
