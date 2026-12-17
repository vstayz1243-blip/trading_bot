import ast
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from backtesting.models import BacktestConfig, OHLCVBar
from backtesting.rebalance import Holdings, Lot, RebalanceRule, build_rebalance_plan
from backtesting.reporting import save_rebalance_report
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot
from backtesting.summary import render_markdown, summarize_reports

NO_COSTS = BacktestConfig(fee_rate=0.0, slippage_rate=0.0)
WEIGHTS = {"A": 0.5, "B": 0.5}
TODAY = date(2026, 12, 10)


def bars(last: datetime, price: float, count: int = 5):
    return tuple(
        OHLCVBar(last - timedelta(days=count - 1 - i), price, price, price, price, 1.0)
        for i in range(count)
    )


def write_plan(
    report_dir: Path, day: date, a_price=100.0, last_rebalance=None, band=0.03, now=None
):
    """A real, verified plan report for 70 A and 60 B closing on ``day``."""
    last = datetime(day.year, day.month, day.day)
    assets = {"A": bars(last, a_price), "B": bars(last, 50.0)}
    held = Holdings(
        cash=0.0,
        lots={
            "A": [Lot(70.0, 80.0, date(2024, 1, 10))],
            "B": [Lot(60.0, 50.0, date(2024, 1, 10))],
        },
        last_rebalance=last_rebalance,
    )
    now = now or datetime(day.year, day.month, day.day, 23, tzinfo=timezone.utc)
    plan = build_rebalance_plan(
        assets, held, WEIGHTS, RebalanceRule(band=band), NO_COSTS, now=now
    )
    snapshots = {
        asset: HistoricalDataSnapshot(
            metadata=HistoricalDataMetadata(
                ticker=asset,
                interval="1d",
                source="local-fixture",
                captured_at=now,
                prices_adjusted=True,
            ),
            bars=asset_bars,
        )
        for asset, asset_bars in assets.items()
    }
    path = report_dir / f"rebalance-{day.isoformat()}.json"
    save_rebalance_report(
        path,
        snapshots=snapshots,
        plan=plan,
        holdings=held,
        weights=WEIGHTS,
        backtest_config=NO_COSTS,
        generated_at=now,
    )
    return path, plan


def write_journal(report_dir: Path, day: date, statuses):
    journal = {
        "dry_run": True,
        "orders_submitted": False,
        "as_of": datetime(day.year, day.month, day.day).isoformat(),
        "orders": [
            {"side": "BUY", "asset": "B", "quantity": 1.0, "notional": 50.0,
             "status": status, "reason": "test"}
            for status in statuses
        ],
    }
    path = report_dir / f"dry-run-{day.isoformat()}.json"
    path.write_text(json.dumps(journal), encoding="utf-8")
    return path


def test_only_reports_inside_the_window_are_summarized_in_date_order(tmp_path):
    write_plan(tmp_path, date(2026, 12, 9), a_price=110.0)
    write_plan(tmp_path, date(2026, 12, 4))  # first day of a 7-day window
    write_plan(tmp_path, date(2026, 12, 3))  # one day too old
    write_plan(tmp_path, date(2026, 12, 11))  # after today

    summary = summarize_reports(tmp_path, days=7, today=TODAY)

    assert summary.start == date(2026, 12, 4) and summary.end == TODAY
    assert [run.day for run in summary.runs] == [date(2026, 12, 4), date(2026, 12, 9)]
    first, last = summary.runs
    # 7000 A + 3000 B, then 7700 A + 3000 B.
    assert first.equity == pytest.approx(10_000.0)
    assert last.equity == pytest.approx(10_700.0)
    assert first.due and first.orders == 2 and not first.stale
    assert summary.skipped == 0

    asset_a = summary.assets[0]
    assert asset_a.asset == "A"
    assert asset_a.deviations_pp[0] == pytest.approx(20.0)
    assert asset_a.deviations_pp[1] == pytest.approx((7700 / 10_700 - 0.5) * 100)
    assert asset_a.target_weight == 0.5
    assert summary.band == 0.03
    assert summary.max_abs_deviation == pytest.approx(7700 / 10_700 - 0.5)
    assert [asset.asset for asset in summary.outside_band] == ["A", "B"]

    assert len(summarize_reports(tmp_path, days=1, today=TODAY).runs) == 0
    assert len(summarize_reports(tmp_path, days=2, today=TODAY).runs) == 1
    with pytest.raises(ValueError):
        summarize_reports(tmp_path, days=0, today=TODAY)
    with pytest.raises(ValueError):
        summarize_reports(tmp_path / "missing", today=TODAY)


def test_tampered_report_is_skipped_and_counted(tmp_path):
    write_plan(tmp_path, date(2026, 12, 8))
    path, _ = write_plan(tmp_path, date(2026, 12, 9))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["equity"] = 1_000_000.0
    path.write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "rebalance-garbage.json").write_text("{not json", encoding="utf-8")

    summary = summarize_reports(tmp_path, today=TODAY)

    assert [run.day for run in summary.runs] == [date(2026, 12, 8)]
    assert summary.skipped == 2
    assert summary.skipped_files == ("rebalance-2026-12-09.json", "rebalance-garbage.json")
    markdown = render_markdown(summary)
    assert "2 Bericht(e) nicht verifizierbar" in markdown
    assert "1000000" not in markdown


def test_next_due_date_follows_the_last_rebalance_and_the_interval(tmp_path):
    write_plan(tmp_path, date(2026, 12, 9), last_rebalance=date(2026, 9, 1))

    summary = summarize_reports(tmp_path, today=TODAY)

    assert summary.last_rebalance == date(2026, 9, 1)
    assert summary.every_days == 365
    assert summary.next_due == date(2027, 9, 1)
    assert not summary.runs[0].due
    assert "Nächstes Rebalancing fällig: 2027-09-01" in render_markdown(summary)

    unknown = tmp_path / "unknown"
    unknown.mkdir()
    write_plan(unknown, date(2026, 12, 9))
    summary = summarize_reports(unknown, today=TODAY)
    assert summary.next_due is None
    assert "sofort / unbekannt" in render_markdown(summary)


def test_journal_order_statuses_are_counted_per_run(tmp_path):
    write_plan(tmp_path, date(2026, 12, 8))
    write_plan(tmp_path, date(2026, 12, 9))
    write_journal(tmp_path, date(2026, 12, 9), ["OK", "LIMITED", "BLOCKED", "OK"])

    summary = summarize_reports(tmp_path, today=TODAY)

    without, with_journal = summary.runs
    assert without.statuses is None
    assert with_journal.statuses == {"OK": 2, "LIMITED": 1, "BLOCKED": 1}
    markdown = render_markdown(summary)
    assert "| 2/1/1 |" in markdown and "kein Journal" in markdown

    (tmp_path / "dry-run-2026-12-08.json").write_text("{broken", encoding="utf-8")
    summary = summarize_reports(tmp_path, today=TODAY)
    assert summary.runs[0].statuses is None
    assert summary.unreadable_journals == ("dry-run-2026-12-08.json",)


def test_markdown_warns_about_stale_data_and_says_nothing_was_sent(tmp_path):
    write_plan(tmp_path, date(2026, 12, 9))
    markdown = render_markdown(summarize_reports(tmp_path, today=TODAY))
    assert markdown.startswith("# Rebalancing-Wochenübersicht")
    assert "Zeitraum: 2026-12-04 bis 2026-12-10" in markdown
    assert "A liegt außerhalb des Bands (+20.00 pp)" in markdown
    assert "+20.00 → +20.00 pp" in markdown
    assert markdown.rstrip().endswith("keine Order an einen Broker gesendet.")
    assert "Veraltete Kursdaten" not in markdown

    # Planned ten days after the last close: the plan marks its data stale.
    stale = tmp_path / "stale"
    stale.mkdir()
    write_plan(stale, date(2026, 12, 4), now=datetime(2026, 12, 14, tzinfo=timezone.utc))
    summary = summarize_reports(stale, today=TODAY)
    assert summary.runs[0].stale
    assert "Veraltete Kursdaten im Lauf vom 2026-12-04" in render_markdown(summary)

    empty = tmp_path / "empty"
    empty.mkdir()
    markdown = render_markdown(summarize_reports(empty, today=TODAY))
    assert "Keine verifizierten Rebalancing-Berichte" in markdown
    assert "- Keine." in markdown


def test_summary_command_prints_and_writes_markdown(tmp_path, capsys):
    from backtesting.cli import main

    today = date.today()
    write_plan(tmp_path, today - timedelta(days=1))
    out = tmp_path / "out" / "summary.md"

    assert main(["summary", "--report-dir", str(tmp_path), "--days", "7", "--out", str(out)]) == 0

    printed = capsys.readouterr().out
    assert "# Rebalancing-Wochenübersicht" in printed
    assert out.read_text(encoding="utf-8") in printed
    assert "keine Order an einen Broker gesendet" in out.read_text(encoding="utf-8")

    with pytest.raises(SystemExit):
        main(["summary", "--report-dir", str(tmp_path / "missing")])
    with pytest.raises(SystemExit):
        main(["summary", "--report-dir", str(tmp_path), "--days", "0"])


def test_summary_out_date_placeholder_becomes_the_last_day_of_the_period(tmp_path):
    from backtesting.cli import build_summary_parser, run_summary_cli

    write_plan(tmp_path, TODAY - timedelta(days=1))
    pattern = tmp_path / "weekly" / "weekly-summary-{date}.md"
    args = build_summary_parser().parse_args(
        ["--report-dir", str(tmp_path), "--days", "7", "--out", str(pattern)]
    )

    markdown = run_summary_cli(args, today=TODAY)

    expected = tmp_path / "weekly" / f"weekly-summary-{TODAY.isoformat()}.md"
    assert args.out == expected
    assert expected.read_text(encoding="utf-8") == markdown
    assert not pattern.exists()


def test_summary_command_reports_the_resolved_out_path(tmp_path, capsys):
    from backtesting.cli import main

    write_plan(tmp_path, date.today() - timedelta(days=1))
    pattern = tmp_path / "weekly-summary-{date}.md"

    assert main(["summary", "--report-dir", str(tmp_path), "--out", str(pattern)]) == 0

    expected = tmp_path / f"weekly-summary-{date.today().isoformat()}.md"
    assert expected.is_file()
    assert f"Summary written: {expected}" in capsys.readouterr().out


def test_module_does_not_import_broker_or_execution_code():
    source = Path(__file__).resolve().parents[2] / "backtesting" / "summary.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "collections", "dataclasses", "datetime", "json", "pathlib", "typing", "backtesting"}


def test_assets_dropped_from_the_portfolio_do_not_raise_band_warnings(tmp_path):
    # Monday: three assets, C far below its target. Wednesday: only A and B.
    day = date(2026, 12, 7)
    last = datetime(day.year, day.month, day.day)
    assets = {"A": bars(last, 100.0), "B": bars(last, 50.0), "C": bars(last, 10.0)}
    weights = {"A": 0.4, "B": 0.3, "C": 0.3}
    held = Holdings(cash=0.0, lots={"A": [Lot(70.0, 80.0)], "B": [Lot(60.0, 50.0)]})
    now = datetime(day.year, day.month, day.day, 23, tzinfo=timezone.utc)
    plan = build_rebalance_plan(assets, held, weights, RebalanceRule(), NO_COSTS, now=now)
    snapshots = {
        asset: HistoricalDataSnapshot(
            metadata=HistoricalDataMetadata(
                ticker=asset, interval="1d", source="local-fixture",
                captured_at=now, prices_adjusted=True,
            ),
            bars=asset_bars,
        )
        for asset, asset_bars in assets.items()
    }
    save_rebalance_report(
        tmp_path / f"rebalance-{day.isoformat()}.json", snapshots=snapshots, plan=plan,
        holdings=held, weights=weights, backtest_config=NO_COSTS, generated_at=now,
    )
    write_plan(tmp_path, date(2026, 12, 9), a_price=60.0)

    summary = summarize_reports(tmp_path, days=7, today=TODAY)

    by_name = {asset.asset: asset for asset in summary.assets}
    assert by_name["C"].in_latest is False
    assert "C" not in [asset.asset for asset in summary.outside_band]
    assert "C" not in render_markdown(summary).split("## Warnungen")[-1]


def write_status(report_dir: Path, day: date, succeeded: bool):
    path = report_dir / f"run-status-{day.isoformat()}.json"
    path.write_text(json.dumps({
        "date": day.isoformat(),
        "succeeded": succeeded,
        "attempts": [{"attempt": 1, "succeeded": succeeded}],
        "dry_run": True,
        "orders_submitted": False,
    }), encoding="utf-8")


def test_run_status_outcomes_and_missed_weekdays_are_listed(tmp_path):
    # TODAY is Thursday 2026-12-10; Mon ok, Tue failed, Wed missing.
    write_plan(tmp_path, date(2026, 12, 7))
    write_status(tmp_path, date(2026, 12, 7), True)
    write_status(tmp_path, date(2026, 12, 8), False)
    (tmp_path / "run-status-2026-12-10.json").write_text("{broken", encoding="utf-8")

    summary = summarize_reports(tmp_path, days=7, today=TODAY)

    assert [entry.day for entry in summary.run_statuses] == [
        date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 10),
    ]
    # Today is never counted as missed, even with a broken status file.
    assert summary.missed_runs == (date(2026, 12, 8), date(2026, 12, 9))
    markdown = render_markdown(summary)
    assert "## Lauf-Status des Bots" in markdown
    assert "| 2026-12-07 | erfolgreich | 1 |" in markdown
    assert "| 2026-12-08 | fehlgeschlagen | 1 |" in markdown
    assert "| 2026-12-10 | nicht lesbar | 0 |" in markdown
    assert "2 Werktag(e) ohne erfolgreichen Bot-Lauf: 2026-12-08, 2026-12-09" in markdown


def test_without_run_status_files_the_page_is_unchanged(tmp_path):
    write_plan(tmp_path, date(2026, 12, 9))
    summary = summarize_reports(tmp_path, today=TODAY)
    assert summary.run_statuses == () and summary.missed_runs == ()
    assert "Lauf-Status" not in render_markdown(summary)


def test_the_position_cap_warning_of_the_latest_journal_is_listed(tmp_path):
    write_plan(tmp_path, date(2026, 12, 8))
    write_plan(tmp_path, date(2026, 12, 9))
    old = write_journal(tmp_path, date(2026, 12, 8), ["OK"])
    journal = json.loads(old.read_text())
    journal["position_cap_warning"] = {"message": "Alte Warnung"}
    old.write_text(json.dumps(journal))
    latest = write_journal(tmp_path, date(2026, 12, 9), ["OK"])
    journal = json.loads(latest.read_text())
    journal["position_cap_warning"] = {"message": "Fester Positions-Cap 5.000 € liegt unter Ziel + Band"}
    latest.write_text(json.dumps(journal))

    summary = summarize_reports(tmp_path, today=TODAY)

    assert summary.cap_warning.startswith("Fester Positions-Cap 5.000 €")
    markdown = render_markdown(summary)
    assert "- Fester Positions-Cap 5.000 € liegt unter Ziel + Band" in markdown
    assert "Alte Warnung" not in markdown


def test_no_position_cap_warning_without_one_in_the_journal(tmp_path):
    write_plan(tmp_path, date(2026, 12, 9))
    write_journal(tmp_path, date(2026, 12, 9), ["OK"])

    assert summarize_reports(tmp_path, today=TODAY).cap_warning is None
