"""Missed-run detection: fake clock, tmp dirs, no network, no notifications."""

import asyncio
import json
import logging
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace

import pytest

from backtesting.run_health import (
    check_run_health,
    last_expected_day,
    read_run_statuses,
    weekdays,
)
from bot.rebalance_bot import RebalanceBot
from bot.run_guard import write_run_status

# Monday 2026-12-14; the week before runs Mon 12-07 .. Fri 12-11.
MONDAY = date(2026, 12, 14)


def at(day: date, hour: int = 12, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute))


def status(report_dir, day: date, succeeded=True):
    attempt = {"attempt": 1, "started_at": "x", "finished_at": "x", "succeeded": succeeded}
    return write_run_status(report_dir, at(day, 22, 30), [attempt], None)


class Recorder:
    def __init__(self):
        self.messages = []

    def notify(self, title, message):
        self.messages.append((title, message))


# --- the pure check ------------------------------------------------------------


def test_weekdays_and_the_cutoff_for_today():
    assert weekdays(date(2026, 12, 11), date(2026, 12, 14)) == (
        date(2026, 12, 11), date(2026, 12, 14),
    )
    assert last_expected_day(at(MONDAY, 23, 14)) == date(2026, 12, 13)
    assert last_expected_day(at(MONDAY, 23, 15)) == MONDAY
    assert last_expected_day(at(MONDAY, 23, 59), exclude_today=True) == date(2026, 12, 13)


def test_all_runs_succeeded_is_healthy(tmp_path):
    for offset in range(5):
        status(tmp_path, date(2026, 12, 7) + timedelta(days=offset))

    health = check_run_health(tmp_path, at(MONDAY, 12))

    assert health.last_success == date(2026, 12, 11)
    assert health.missed == () and health.missed_since_success == ()
    assert not health.overdue
    assert "in Ordnung" in health.message()


def test_today_counts_only_after_run_time_plus_grace(tmp_path):
    status(tmp_path, date(2026, 12, 11))

    before = check_run_health(tmp_path, at(MONDAY, 22, 45))
    after = check_run_health(tmp_path, at(MONDAY, 23, 30))

    assert before.missed == () and not before.overdue
    assert after.missed == (MONDAY,)
    assert not after.overdue  # one missed run is not yet overdue


def test_weekends_are_not_missed_and_overdue_after_more_than_two_weekdays(tmp_path):
    status(tmp_path, date(2026, 12, 7))  # Monday
    status(tmp_path, date(2026, 12, 8), succeeded=False)

    wednesday = check_run_health(tmp_path, at(date(2026, 12, 9), 23, 30))
    thursday = check_run_health(tmp_path, at(date(2026, 12, 10), 23, 30))
    next_monday = check_run_health(tmp_path, at(MONDAY, 9))

    assert wednesday.missed_since_success == (date(2026, 12, 8), date(2026, 12, 9))
    assert not wednesday.overdue
    assert thursday.overdue
    assert next_monday.missed == (
        date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11),
    )
    assert "ÜBERFÄLLIG" in next_monday.message()


def test_days_before_the_first_status_file_are_not_missed(tmp_path):
    status(tmp_path, date(2026, 12, 11))

    health = check_run_health(tmp_path, at(MONDAY, 12), days=14)

    assert health.missed == ()
    assert health.last_success == date(2026, 12, 11)


def test_no_status_files_or_no_directory_is_overdue_with_a_clear_message(tmp_path):
    empty = check_run_health(tmp_path, at(MONDAY))
    missing = check_run_health(tmp_path / "missing", at(MONDAY))

    assert empty.overdue and empty.last_success is None and not empty.has_status_files
    assert "Keine Lauf-Status-Dateien" in empty.message()
    assert missing.overdue and not missing.report_dir_exists
    assert "Berichtsordner fehlt" in missing.message()


def test_corrupt_status_counts_as_not_succeeded_and_is_logged(tmp_path, caplog):
    status(tmp_path, date(2026, 12, 10))
    (tmp_path / "run-status-2026-12-11.json").write_text("{not json")
    (tmp_path / "run-status-2026-12-09.json").write_text("[1, 2]")
    (tmp_path / "run-status-garbage.json").write_text("{}")

    with caplog.at_level(logging.WARNING):
        health = check_run_health(tmp_path, at(MONDAY))

    assert health.missed == (date(2026, 12, 9), date(2026, 12, 11))
    assert health.last_success == date(2026, 12, 10)
    assert health.unreadable == ("run-status-2026-12-09.json", "run-status-2026-12-11.json")
    assert "nicht lesbar" in caplog.text
    assert "Nicht lesbare Status-Dateien" in health.message()


def test_status_files_written_by_the_bot_are_read_back(tmp_path):
    status(tmp_path, MONDAY, succeeded=False)
    (entry,) = read_run_statuses(tmp_path)
    assert (entry.day, entry.succeeded, entry.attempts, entry.unreadable) == (MONDAY, False, 1, None)


def test_future_status_files_are_ignored(tmp_path):
    status(tmp_path, date(2026, 12, 20))
    assert check_run_health(tmp_path, at(MONDAY)).overdue


@pytest.mark.parametrize("kwargs", [{"days": 0}, {"max_age_weekdays": -1}, {"days": True}])
def test_invalid_arguments_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        check_run_health(tmp_path, at(MONDAY), **kwargs)


# --- the bot's own check before a run ------------------------------------------


def make_bot(tmp_path, notifier, refresh_result=None):
    portfolio = tmp_path / "portfolio.json"
    portfolio.write_text(json.dumps({
        "name": "health test",
        "assets": {"A": {"weight": 0.5}, "B": {"weight": 0.5}},
        "report_dir": str(tmp_path / "reports"),
        "holdings_file": str(tmp_path / "holdings.json"),
    }))
    bot = RebalanceBot(
        portfolio,
        refresh=lambda portfolio: None,
        clock=lambda: at(MONDAY, 22, 30),
        notifier=notifier,
        settings=SimpleNamespace(dry_run=True),
        retries=0,
    )
    journal = tmp_path / "reports" / "dry-run.json"
    bot.run_once = lambda: journal
    return bot, journal


def test_a_run_warns_and_notifies_once_about_missed_earlier_runs(tmp_path, caplog):
    notifier = Recorder()
    bot, journal = make_bot(tmp_path, notifier)
    status(tmp_path / "reports", date(2026, 12, 9))  # Wed ok, Thu and Fri missed

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(bot.run_guarded()) == journal

    assert "2026-12-10, 2026-12-11" in caplog.text
    assert len(notifier.messages) == 1
    assert "Verpasste Dry-Run-Läufe: 2" in notifier.messages[0][1]
    # The run itself still wrote its status.
    assert (tmp_path / "reports" / "run-status-2026-12-14.json").is_file()


def test_a_first_run_or_a_healthy_history_does_not_notify(tmp_path):
    notifier = Recorder()
    bot, _ = make_bot(tmp_path, notifier)
    asyncio.run(bot.run_guarded())  # no status files yet
    status(tmp_path / "reports", date(2026, 12, 11))
    asyncio.run(bot.run_guarded())
    assert notifier.messages == []


def test_a_broken_check_never_blocks_the_run(tmp_path, monkeypatch, caplog):
    import bot.rebalance_bot as rebalance_bot

    def broken(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(rebalance_bot, "check_run_health", broken)
    bot, journal = make_bot(tmp_path, Recorder())

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(bot.run_guarded()) == journal
    assert "Prüfung auf verpasste Läufe fehlgeschlagen" in caplog.text


# --- main.py --check-health ------------------------------------------------------


def health_args(tmp_path, *extra):
    from main import build_parser

    portfolio = tmp_path / "portfolio.json"
    portfolio.write_text(json.dumps({
        "name": "health test",
        "assets": {"A": {"weight": 0.5}, "B": {"weight": 0.5}},
        "report_dir": str(tmp_path / "reports"),
        "holdings_file": str(tmp_path / "holdings.json"),
    }))
    return build_parser().parse_args(["--check-health", "--portfolio", str(portfolio), *extra])


def test_check_health_overdue_warns_notifies_and_exits_1(tmp_path, capsys, caplog):
    from main import check_health

    status(tmp_path / "reports", date(2026, 12, 9))
    notifier = Recorder()

    with caplog.at_level(logging.WARNING):
        code = check_health(health_args(tmp_path), now=at(MONDAY, 23, 30), notifier=notifier)

    assert code == 1
    out = capsys.readouterr().out
    assert "Letzter erfolgreicher Lauf: 2026-12-09" in out and "ÜBERFÄLLIG" in out
    assert "überfällig" in caplog.text
    assert len(notifier.messages) == 1


def test_check_health_ok_exits_0_without_notification(tmp_path, capsys):
    from main import check_health

    status(tmp_path / "reports", date(2026, 12, 11))
    notifier = Recorder()

    assert check_health(health_args(tmp_path), now=at(MONDAY, 12), notifier=notifier) == 0
    assert "in Ordnung" in capsys.readouterr().out
    assert notifier.messages == []


def test_check_health_grace_follows_the_retry_settings(tmp_path):
    from main import check_health

    status(tmp_path / "reports", date(2026, 12, 9))  # Thu, Fri missed
    notifier = Recorder()
    # 22:30 + 0 retries + 15 min: Monday counts from 22:45 on -> 3 missed.
    args = health_args(tmp_path, "--retries", "0")
    assert check_health(args, now=at(MONDAY, 22, 50), notifier=notifier) == 1
    # Default grace (2 x 15 + 15 min): Monday does not count yet.
    assert check_health(health_args(tmp_path), now=at(MONDAY, 22, 50), notifier=notifier) == 0


def test_main_check_health_runs_no_bot(tmp_path, monkeypatch):
    import bot.rebalance_bot as rebalance_bot
    import main

    class NoBot:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the bot must not be created")

    monkeypatch.setattr(rebalance_bot, "RebalanceBot", NoBot)
    args = health_args(tmp_path)
    # No status files: overdue, exit code 1; the notifier is the patched
    # no-op MacNotifier from conftest.
    code = asyncio.run(main.main(["--check-health", "--portfolio", args.portfolio]))
    assert code == 1
