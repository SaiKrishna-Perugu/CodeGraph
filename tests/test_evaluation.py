import importlib
import sys

from codegraph.evaluation import CallTracer, compare


def test_runtime_trace_confirms_static_graph(indexed, sample_repo):
    sys.path.insert(0, str(sample_repo))
    try:
        for m in [m for m in sys.modules if m == "shop" or m.startswith("shop.")]:
            del sys.modules[m]
        service = importlib.import_module("shop.service")
        tracer = CallTracer(sample_repo)
        tracer.run(service.helper)
    finally:
        sys.path.remove(str(sample_repo))
        for m in [m for m in sys.modules if m == "shop" or m.startswith("shop.")]:
            del sys.modules[m]

    expected = {
        ("shop.service.helper", "shop.service.helper.inner"),
        ("shop.service.helper.inner", "shop.service.checkout"),
        ("shop.service.checkout", "shop.models.Order.__init__"),
        ("shop.service.checkout", "shop.models.Order.total"),
        ("shop.service.checkout", "shop.payments.charge"),
        ("shop.payments.charge", "shop.payments._gateway"),
        ("shop.service.checkout", "shop.models.Order.submit"),
        ("shop.models.Order.submit", "shop.models.Base.validate"),
        ("shop.models.Order.submit", "shop.models.Base.save"),
        ("shop.models.Base.save", "shop.models.persist"),
    }
    assert expected <= tracer.edges

    report = compare(indexed.store, tracer.edges)
    assert report["recall"] == 1.0
    assert report["precision_lower_bound"] == 1.0
    assert set(report["by_confidence"]) == {"exact", "import", "inherited", "inferred"}


def test_eval_cli_requires_explicit_consent(sample_repo, tmp_path):
    from typer.testing import CliRunner

    from codegraph.cli import app

    db = str(tmp_path / "e.db")
    runner = CliRunner()
    assert runner.invoke(app, ["index", str(sample_repo), "--db", db]).exit_code == 0
    r = runner.invoke(app, ["eval-trace", str(sample_repo), "--db", db])
    assert r.exit_code == 2
