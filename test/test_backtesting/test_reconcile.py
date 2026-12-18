import argparse
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from backtesting.cli import capture_snapshot, main, run_refresh
from backtesting.models import OHLCVBar
from backtesting.portfolio_file import load_portfolio_file
from backtesting.reconcile import reconcile_reports, render_markdown
from backtesting.reporting import load_rebalance_report
from bot.rebalance_bot import apply_risk_limits, limits_journal
from config.risk_limits import PortfolioRiskLimits

NOW = datetime(2026, 12, 10, 22, 0, tzinfo=timezone.utc)
TODAY = date(2026, 12, 10)
AS_OF = "2026-12-09"


class Provider:
    """Nine daily bars from 1 Dec; ``extra`` bars after them (later days)."""

    prices = {"AAA.DE": 100.0, "BBB.DE": 50.0}
    extra = 0
    extra_price = None

    def __init__(self):
        self.last_repairs = {"dropped": 0, "clamped": 0, "spikes": 0}

    def fetch(self, ticker, period, interval, start=None, end=None, repair=False):
        price = self.prices[ticker]
        bars = [
            OHLCVBar(datetime(2026, 12, 1) + timedelta(days=i), price, price, price, price, 1.0)
            for i in range(9)
        ]
        late = self.extra_price or price
        bars += [
            OHLCVBar(datetime(2026, 12, 10) + timedelta(days=i), late, late, late, late, 1.0)
            for i in range(self.extra)
        ]
        return bars


def provider(prices=None, extra=0, extra_price=None):
    return type(
        "P", (Provider,),
        {"prices": prices or dict(Provider.prices), "extra": extra, "extra_price": extra_price},
    )


@pytest.fixture
def portfolio(tmp_path):
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps({
        "name": "test",
        "assets": {"AAA.DE": {"weight": 0.5, "exemption": 0.3}, "BBB.DE": {}},
        "rule": {"band": 0.03, "every_days": 365, "invest_cash": True},
        "costs": {"fee_rate": 0.0, "slippage_rate": 0.001},
        "tax": {"allowance": 0.0},
        "history": "1y",
        "data_dir": str(tmp_path / "data"),
        "holdings_file": str(tmp_path / "holdings.json"),
        "report_dir": str(tmp_path / "reports"),
    }))
    (tmp_path / "holdings.json").write_text(json.dumps({
        "cash": 500,
        "lots": {
            "AAA.DE": [{"quantity": 70, "unit_cost": 80.0, "bought": "2024-01-02"}],
            "BBB.DE": [{"quantity": 60, "unit_cost": 50.0}],
        },
    }))
    return load_portfolio_file(path)


def refresh(portfolio, **kwargs):
    return run_refresh(
        portfolio, provider_factory=kwargs.pop("factory", provider()), now=lambda: NOW, **kwargs
    )


def write_journal(report_path, plan, limits=None, **overrides):
    """A dry-run journal as the bot writes it, from the bot's own limit code."""
    limits = limits or PortfolioRiskLimits()
    checked = apply_risk_limits(plan, limits)
    journal = {
        "dry_run": True,
        "orders_submitted": False,
        "as_of": plan.as_of.isoformat(),
        "plan_report": str(report_path),
        "risk_limits": limits_journal(plan, limits),
        "orders": [
            {
                "side": order.side,
                "asset": order.asset,
                "notional": order.notional,
                "status": order.status,
            }
            for order in checked
        ],
    }
    journal.update(overrides)
    path = report_path.parent / f"dry-run-{plan.as_of.date().isoformat()}.json"
    path.write_text(json.dumps(journal))
    return path


def only_day(result):
    assert len(result.days) == 1
    return result.days[0]


def test_refresh_archives_the_snapshots_and_records_invest_cash(portfolio):
    report_path, _ = refresh(portfolio)

    archive = portfolio.report_dir / "snapshots" / AS_OF
    assert sorted(p.name for p in archive.iterdir()) == ["aaa.de-1d.json", "bbb.de-1d.json"]
    assert (archive / "aaa.de-1d.json").read_bytes() == portfolio.snapshot_path("AAA.DE").read_bytes()
    assert load_rebalance_report(report_path)["invest_cash"] is True


def test_a_plan_and_journal_from_the_same_run_reconcile_exactly(portfolio):
    report_path, plan = refresh(portfolio)
    assert plan.orders  # the check is not trivial: the plan trades
    write_journal(report_path, plan)

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert day.recomputation == "exact"
    assert day.problems == () and day.differences == ()
    assert not day.failed


def test_the_archive_keeps_the_recomputation_exact_after_new_prices(portfolio):
    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan)
    # The next day's refresh overwrites the current snapshots, with a newer
    # price date and changed (adjusted) history.
    later_path, _ = refresh(
        portfolio, factory=provider({"AAA.DE": 120.0, "BBB.DE": 40.0}, extra=1)
    )
    assert later_path != report_path

    first, later = reconcile_reports(portfolio, today=TODAY).days

    assert first.day.isoformat() == AS_OF and later.journal is None
    assert first.recomputation == "exact"
    assert first.differences == () and not first.failed


def recapture(portfolio, factory):
    """Overwrite only the current snapshots (not the plan) and drop the archive."""
    for path in (portfolio.report_dir / "snapshots" / AS_OF).iterdir():
        path.unlink()
    for ticker in portfolio.tickers:
        capture_snapshot(
            argparse.Namespace(
                ticker=ticker, interval="1d", period="1y", start=None, end=None,
                out=portfolio.snapshot_path(ticker), overwrite=True, repair_ohlc=True,
            ),
            provider_factory=factory,
            now=lambda: NOW,
        )


def test_without_archive_changed_prices_give_a_reported_approximation(portfolio):
    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan)
    # Adjusted history changed afterwards (e.g. a dividend), same price dates.
    recapture(portfolio, provider({"AAA.DE": 90.0, "BBB.DE": 50.0}))

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert day.recomputation == "approximate"
    assert any(diff.check == "plan" for diff in day.differences)
    assert any("Näherung" in note for note in day.notes)
    assert not day.failed  # an approximation only reports


def test_prices_after_the_plan_date_are_not_used(portfolio):
    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan)
    # Same history, plus later days at a very different price.
    recapture(portfolio, provider(extra=3, extra_price=500.0))

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert day.recomputation == "approximate"  # the files differ ...
    assert day.differences == ()  # ... but only after the price date


def test_journal_orders_that_do_not_match_the_limits_fail(portfolio):
    report_path, plan = refresh(portfolio)
    journal_path = write_journal(report_path, plan)
    journal = json.loads(journal_path.read_text())
    journal["orders"][0]["notional"] += 50.0
    journal_path.write_text(json.dumps(journal))

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert [diff.check for diff in day.differences] == ["limits"]
    assert day.failed


@pytest.mark.parametrize(
    ("overrides", "problem"),
    [
        ({"dry_run": False}, "nicht als Dry-Run"),
        ({"orders_submitted": True}, "gesendete Orders"),
        ({"as_of": "2026-12-08T00:00:00"}, "Kurstag"),
        ({"plan_report": "reports/rebalance-2026-12-08.json"}, "anderen Plan"),
        ({"risk_limits": {"type": "other"}}, "Unbekannte Art"),
    ],
)
def test_journal_evidence_problems_fail(portfolio, overrides, problem):
    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan, **overrides)

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert any(problem in text for text in day.problems)
    assert day.failed


def test_a_modified_plan_report_fails_its_checksum(portfolio):
    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan)
    report = json.loads(report_path.read_text())
    report["equity"] += 1.0
    report_path.write_text(json.dumps(report))

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert day.recomputation is None
    assert any("nicht verifizierbar" in text for text in day.problems)
    assert day.failed


def test_old_journals_without_limits_and_plans_without_journal_are_notes(portfolio):
    report_path, plan = refresh(portfolio)

    day = only_day(reconcile_reports(portfolio, today=TODAY))
    assert day.journal is None and not day.failed
    assert any("Kein Dry-Run-Journal" in note for note in day.notes)

    for old_limits in (None, {"max_order_value": 500.0, "max_position_value": 1000.0}):
        write_journal(report_path, plan, risk_limits=old_limits)
        day = only_day(reconcile_reports(portfolio, today=TODAY))
        assert not day.failed
        assert any("älteres Format" in note for note in day.notes)


def test_the_window_selects_report_dates(portfolio):
    refresh(portfolio)

    assert reconcile_reports(portfolio, today=TODAY, days=1).days == ()
    assert len(reconcile_reports(portfolio, today=TODAY, days=2).days) == 1
    with pytest.raises(ValueError):
        reconcile_reports(portfolio, today=TODAY, days=0)


def test_markdown_lists_each_day_and_the_result(portfolio):
    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan)

    markdown = render_markdown(reconcile_reports(portfolio, today=TODAY))

    assert f"| {AS_OF} | ja | exakt | 0 | ok |" in markdown
    assert "Ergebnis: keine Fehler." in markdown
    assert "keine Order" in markdown


def test_reconcile_command_exit_code_and_out_file(portfolio, tmp_path, capsys):
    report_path, plan = refresh(portfolio)
    journal_path = write_journal(report_path, plan)
    portfolio_path = tmp_path / "portfolio.json"
    out = tmp_path / "out" / "reconcile-{date}.md"
    args = ["reconcile", "--portfolio", str(portfolio_path), "--days", "3650", "--out", str(out)]

    assert main(args) == 0
    assert "Ergebnis: keine Fehler." in capsys.readouterr().out
    written = list((tmp_path / "out").glob("reconcile-*.md"))
    assert len(written) == 1 and "{date}" not in written[0].name

    journal = json.loads(journal_path.read_text())
    journal["dry_run"] = False
    journal_path.write_text(json.dumps(journal))
    assert main(args) == 1


def test_an_exact_recomputation_that_differs_fails(portfolio, monkeypatch):
    import dataclasses

    import backtesting.reconcile as reconcile

    report_path, plan = refresh(portfolio)
    write_journal(report_path, plan)
    original = reconcile.build_rebalance_plan

    def changed_planner(*args, **kwargs):  # e.g. the planning code changed
        planned = original(*args, **kwargs)
        return dataclasses.replace(planned, equity=planned.equity + 100.0)

    monkeypatch.setattr(reconcile, "build_rebalance_plan", changed_planner)

    day = only_day(reconcile_reports(portfolio, today=TODAY))

    assert day.recomputation == "exact"
    assert [(diff.check, diff.item) for diff in day.differences] == [("plan", "equity")]
    assert day.failed


def test_a_failing_archive_does_not_fail_the_refresh(portfolio, monkeypatch, caplog):
    import backtesting.cli as cli

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "archive_snapshots", broken)

    report_path, _ = refresh(portfolio)

    assert report_path.exists()
    assert "Snapshot archive not written" in caplog.text


def test_summary_with_reconcile_adds_the_result_and_writes_the_details(portfolio, tmp_path, capsys):
    report_path, plan = refresh(portfolio)
    journal_path = write_journal(report_path, plan)
    out = tmp_path / "weekly" / "weekly-summary-{date}.md"
    args = [
        "summary", "--report-dir", str(portfolio.report_dir), "--days", "3650",
        "--out", str(out), "--reconcile", str(tmp_path / "portfolio.json"),
    ]

    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "## Abgleich (reconcile)" in printed
    assert "1 Plan/Pläne: 1 exakt, 0 als Näherung nachgerechnet." in printed
    assert "Ergebnis: keine Fehler." in printed
    [details] = (tmp_path / "weekly").glob("reconcile-*.md")
    [summary] = (tmp_path / "weekly").glob("weekly-summary-*.md")
    assert f"Details: `{details.name}`" in summary.read_text()
    assert "# Abgleich: Dry-Run-Journale" in details.read_text()

    journal = json.loads(journal_path.read_text())
    journal["orders_submitted"] = True
    journal_path.write_text(json.dumps(journal))
    assert main(args) == 1
    assert f"FEHLER an {AS_OF}." in summary.read_text()  # still written


def test_summary_still_written_when_the_reconciliation_cannot_run(portfolio, tmp_path, capsys):
    refresh(portfolio)
    out = tmp_path / "weekly-summary.md"

    code = main([
        "summary", "--report-dir", str(portfolio.report_dir), "--days", "3650",
        "--out", str(out), "--reconcile", str(tmp_path / "missing.json"),
    ])

    assert code == 1
    assert "Abgleich nicht möglich" in out.read_text()
    assert "Reconciliation written" not in capsys.readouterr().out
