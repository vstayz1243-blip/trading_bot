import asyncio
import json
import socket
import urllib.error
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
import requests

from bot.rebalance_bot import RebalanceBot
from bot.run_guard import MacNotifier, is_transient, safe_notify, write_run_status
from client.exceptions import (
    Trading212APIError,
    Trading212AuthenticationError,
    Trading212ConnectionError,
    Trading212OrderStatusUnknown,
)


def write_portfolio(tmp_path):
    path = tmp_path / "portfolio.json"
    path.write_text(json.dumps({
        "name": "guard test",
        "assets": {"A": {"weight": 0.5}, "B": {"weight": 0.5}},
        "report_dir": str(tmp_path / "reports"),
        "holdings_file": str(tmp_path / "holdings.json"),
    }))
    return path


def caused_by(outer, inner):
    try:
        try:
            raise inner
        except BaseException as exc:
            raise outer from exc
    except BaseException as exc:
        return exc


# --- classification --------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        Trading212ConnectionError("Verbindung zu Trading 212 fehlgeschlagen."),
        Trading212APIError("Trading-212-Rate-Limit aktiv."),
        requests.ConnectionError("no route"),
        requests.Timeout("timeout"),
        TimeoutError(),
        ConnectionResetError(),
        socket.gaierror(8, "nodename nor servname provided"),
        urllib.error.URLError("offline"),
        ValueError("No historical data returned for IUSA.DE."),
        ValueError("No valid historical bars returned for EXSA.DE."),
        caused_by(KeyError("x"), requests.ConnectionError("no route")),
    ],
)
def test_network_failures_are_transient(exc):
    assert is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Sicherheitsabbruch: der Rebalancing-Bot läuft nur im Dry-Run."),
        caused_by(RuntimeError("Sicherheitsabbruch"), TimeoutError()),
        Trading212OrderStatusUnknown("unclear"),
        Trading212AuthenticationError("auth"),
        Trading212APIError("400 bad request"),
        ValueError("Trading 212 returned no available cash."),
        ValueError("Historical data contains missing OHLCV values."),
        KeyError("assets"),
        FileNotFoundError("portfolio.json"),
        TypeError("bad"),
    ],
)
def test_other_failures_are_not_transient(exc):
    assert not is_transient(exc)


# --- the guarded run ---------------------------------------------------------


class Recorder:
    def __init__(self, fail=False):
        self.messages = []
        self.fail = fail

    def notify(self, title, message):
        self.messages.append((title, message))
        if self.fail:
            raise OSError("osascript broken")


def make_bot(tmp_path, outcomes, notifier=None, retries=2, settings=None, **kwargs):
    """A bot whose run_once yields ``outcomes`` in turn (exception or path)."""
    sleeps = []
    calls = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    times = iter(datetime(2026, 12, 14, 22, 30) + timedelta(minutes=i) for i in range(100))
    bot = RebalanceBot(
        write_portfolio(tmp_path),
        refresh=lambda portfolio: None,
        clock=lambda: next(times),
        sleep=fake_sleep,
        retries=retries,
        retry_delay=900,
        notifier=notifier or Recorder(),
        settings=settings or SimpleNamespace(dry_run=True),
        **kwargs,
    )
    results = iter(outcomes)

    def fake_run_once():
        calls.append(1)
        bot._check_dry_run()
        outcome = next(results)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    bot.run_once = fake_run_once
    return bot, sleeps, calls


def status_file(tmp_path):
    (path,) = (tmp_path / "reports").glob("run-status-*.json")
    return path, json.loads(path.read_text())


def test_a_network_failure_is_retried_and_the_second_attempt_succeeds(tmp_path):
    notifier = Recorder()
    journal = tmp_path / "reports" / "dry-run-2026-12-14.json"
    bot, sleeps, calls = make_bot(
        tmp_path, [requests.ConnectionError("offline"), journal], notifier
    )

    assert asyncio.run(bot.run_guarded()) == journal

    assert sleeps == [900.0]
    assert len(calls) == 2
    path, status = status_file(tmp_path)
    assert path.name == "run-status-2026-12-14.json"
    assert status["succeeded"] is True and status["orders_submitted"] is False
    assert [a["succeeded"] for a in status["attempts"]] == [False, True]
    assert status["attempts"][0]["transient"] is True
    assert status["journal"] == str(journal)
    assert notifier.messages == []  # no notification on success by default


def test_after_the_last_retry_the_run_fails_with_status_and_notification(tmp_path):
    notifier = Recorder()
    errors = [Trading212ConnectionError("down")] * 3
    bot, sleeps, calls = make_bot(tmp_path, errors, notifier)

    with pytest.raises(Trading212ConnectionError):
        asyncio.run(bot.run_guarded())

    assert sleeps == [900.0, 900.0]
    assert len(calls) == 3
    _, status = status_file(tmp_path)
    assert status["succeeded"] is False and status["journal"] is None
    assert len(status["attempts"]) == 3
    assert status["attempts"][-1]["error_type"] == "Trading212ConnectionError"
    ((title, message),) = notifier.messages
    assert title == "Trading Bot"
    assert "3 Versuch" in message and "Trading212ConnectionError" in message


def test_a_non_network_error_fails_at_once_without_retry(tmp_path):
    notifier = Recorder()
    bot, sleeps, calls = make_bot(
        tmp_path, [ValueError("Trading 212 returned no available cash.")], notifier
    )

    with pytest.raises(ValueError):
        asyncio.run(bot.run_guarded())

    assert sleeps == [] and len(calls) == 1
    _, status = status_file(tmp_path)
    assert status["attempts"][0]["transient"] is False
    assert len(notifier.messages) == 1


def test_dry_run_is_checked_on_every_attempt_and_never_retried(tmp_path):
    settings = SimpleNamespace(dry_run=True)
    bot, sleeps, calls = make_bot(
        tmp_path, [TimeoutError(), tmp_path / "never.json"], settings=settings
    )

    async def switch_off_then_sleep(seconds):
        sleeps.append(seconds)
        settings.dry_run = False  # someone turns DRY_RUN off between attempts

    bot.sleep = switch_off_then_sleep

    with pytest.raises(RuntimeError, match="Dry-Run"):
        asyncio.run(bot.run_guarded())

    assert sleeps == [900.0]  # no further retry after the safety abort
    assert len(calls) == 2


def test_a_broken_notifier_does_not_mask_the_real_error(tmp_path):
    bot, _, _ = make_bot(tmp_path, [KeyError("assets")], Recorder(fail=True))

    with pytest.raises(KeyError):
        asyncio.run(bot.run_guarded())


def test_notify_on_success_sends_a_notification(tmp_path):
    notifier = Recorder()
    bot, _, _ = make_bot(
        tmp_path, [tmp_path / "j.json"], notifier, notify_on_success=True
    )

    asyncio.run(bot.run_guarded())

    assert notifier.messages and "erfolgreich" in notifier.messages[0][1]


def test_zero_retries_means_a_single_attempt(tmp_path):
    bot, sleeps, calls = make_bot(tmp_path, [TimeoutError()], retries=0)

    with pytest.raises(TimeoutError):
        asyncio.run(bot.run_guarded())
    assert sleeps == [] and len(calls) == 1


@pytest.mark.parametrize(
    "kwargs", [{"retries": -1}, {"retries": True}, {"retry_delay": -1}, {"retry_delay": float("nan")}]
)
def test_invalid_retry_settings_are_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        RebalanceBot(write_portfolio(tmp_path), **kwargs)


def test_the_scheduled_loop_uses_the_retry_policy(tmp_path):
    bot, sleeps, calls = make_bot(
        tmp_path, [TimeoutError(), tmp_path / "j.json", TimeoutError()], retries=1
    )
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            raise asyncio.CancelledError

    bot.sleep = fake_sleep
    bot.clock = lambda: datetime(2026, 12, 14, 22, 0)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(bot.run())

    # wait for 22:30, retry delay, wait for the next run
    assert waits[1] == 900.0
    assert len(calls) == 2


# --- status file and notifier -----------------------------------------------


def test_status_file_is_written_atomically(tmp_path):
    path = write_run_status(tmp_path, datetime(2026, 12, 14, 22, 30), [], None)
    assert json.loads(path.read_text())["succeeded"] is False
    assert not list(tmp_path.glob("*.tmp"))


def test_mac_notifier_passes_the_text_as_arguments_not_as_script():
    calls = []
    notifier = MacNotifier(
        runner=lambda args, **kw: calls.append((args, kw)),
        which=lambda name: "/usr/bin/osascript",
        platform="darwin",
    )

    notifier.notify("Trading Bot", 'Fehler "x"; do shell script "rm -rf /"')

    ((args, kw),) = calls
    assert args[0] == "/usr/bin/osascript"
    script = " ".join(args[1:7])
    assert "rm -rf" not in script
    assert args[-1] == 'Fehler "x"; do shell script "rm -rf /"'
    assert kw["timeout"] == 10 and kw["check"] is False


def test_mac_notifier_is_a_no_op_elsewhere_or_without_osascript():
    calls = []
    MacNotifier(runner=lambda *a, **k: calls.append(a), which=lambda n: "/x", platform="linux").notify("t", "m")
    MacNotifier(runner=lambda *a, **k: calls.append(a), which=lambda n: None, platform="darwin").notify("t", "m")
    assert calls == []


def test_safe_notify_swallows_notifier_errors():
    safe_notify(Recorder(fail=True), "t", "m")


# --- main.py -----------------------------------------------------------------


def test_main_once_returns_exit_code_1_after_a_final_failure(monkeypatch, tmp_path, capsys):
    import bot.rebalance_bot as rebalance_bot
    import main

    created = {}

    class FakeBot:
        def __init__(self, portfolio_path, **kwargs):
            created.update(kwargs)

        async def run_guarded(self):
            raise Trading212ConnectionError("down")

    monkeypatch.setattr(rebalance_bot, "RebalanceBot", FakeBot)
    path = write_portfolio(tmp_path)

    code = asyncio.run(main.main(["--portfolio", str(path), "--once", "--retries", "1", "--retry-delay", "5"]))

    assert code == 1
    assert "fehlgeschlagen" in capsys.readouterr().err
    assert created["retries"] == 1 and created["retry_delay"] == 300.0
    assert created["notify_on_success"] is False


def test_main_defaults_retry_twice_after_fifteen_minutes():
    from main import build_parser

    args = build_parser().parse_args([])
    assert (args.retries, args.retry_delay, args.notify_on_success) == (2, 15.0, False)
    for bad in (["--retries", "-1"], ["--retry-delay", "-5"], ["--retry-delay", "inf"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(bad)
