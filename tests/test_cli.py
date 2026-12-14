from typer.testing import CliRunner

from codegraph.cli import app

runner = CliRunner()


def test_cli_end_to_end(sample_repo, tmp_path):
    db = str(tmp_path / "cli.db")
    r = runner.invoke(app, ["index", str(sample_repo), "--db", db])
    assert r.exit_code == 0, r.output
    assert "4 added" in r.output and "security findings" in r.output

    r = runner.invoke(app, ["callers", "persist", "--db", db])
    assert r.exit_code == 0
    assert "shop.models.Base.save  shop/models.py:3  [exact]" in r.output

    r = runner.invoke(app, ["impact", "persist", "--depth", "2", "--db", db])
    assert "d2 shop.models.Order.submit" in r.output

    r = runner.invoke(app, ["show", "charge", "--db", db])
    assert '"""Charge a card."""' in r.output

    r = runner.invoke(app, ["index", str(sample_repo), "--db", db])
    assert "0 added, 0 changed, 0 deleted, 4 unchanged" in r.output


def test_query_without_index_fails_cleanly(tmp_path):
    r = runner.invoke(app, ["callers", "x", "--db", str(tmp_path / "missing.db")])
    assert r.exit_code == 2
