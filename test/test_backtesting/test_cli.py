import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.cli import (
    build_capture_parser,
    build_parser,
    capture_snapshot,
    load_snapshot,
    main,
    run_backtest,
)
from backtesting.reporting import load_backtest_report
from backtesting.models import OHLCVBar
from backtesting.service import BacktestTaskError
from backtesting.snapshots import (
    HistoricalDataMetadata,
    HistoricalDataSnapshot,
    load_csv_snapshot,
    load_json_snapshot,
    save_json_snapshot,
)
from computing.models import TaskType
from computing.orchestrator import ComputingOrchestrator
from config.computing import ComputingSettings


class AlwaysAvailable:
    def can_start(self, *args):
        return True


def make_orchestrator() -> ComputingOrchestrator:
    return ComputingOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )


def make_snapshot() -> HistoricalDataSnapshot:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker="AAPL",
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 2, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=tuple(
            OHLCVBar(
                timestamp=start + timedelta(days=index),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=1_000.0,
            )
            for index in range(60)
        ),
    )


def test_cli_runs_local_snapshot_and_writes_verified_report(tmp_path):
    snapshot_path = save_json_snapshot(
        make_snapshot(),
        tmp_path / "aapl.json",
    )
    report_path = tmp_path / "aapl-report.json"
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(report_path),
            "--initial-capital",
            "2500",
            "--sma-fast-period",
            "10",
            "--sma-slow-period",
            "20",
            "--rsi-period",
            "7",
        ]
    )

    completed_path = asyncio.run(
        run_backtest(args, orchestrator_factory=make_orchestrator)
    )
    report = load_backtest_report(completed_path)

    assert completed_path == report_path
    assert report["snapshot"]["ticker"] == "AAPL"
    assert report["backtest_config"]["initial_capital"] == 2_500.0


def test_cli_rejects_unsupported_snapshot_extension(tmp_path):
    with pytest.raises(ValueError, match=".json or .csv"):
        load_snapshot(tmp_path / "aapl.txt")


def test_cli_rejects_invalid_timeout(tmp_path):
    snapshot_path = save_json_snapshot(
        make_snapshot(),
        tmp_path / "aapl.json",
    )
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "report.json"),
            "--timeout",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="timeout"):
        asyncio.run(run_backtest(args, orchestrator_factory=make_orchestrator))


def slow_backtest(**payload):
    time.sleep(30)


class SlowBacktestOrchestrator(ComputingOrchestrator):
    """Replaces the real backtest handler with one that never finishes."""

    def register_cpu_handler(self, task_type, handler):
        if task_type is TaskType.BACKTEST:
            handler = slow_backtest
        super().register_cpu_handler(task_type, handler)


def make_slow_orchestrator() -> ComputingOrchestrator:
    return SlowBacktestOrchestrator(
        settings=ComputingSettings(
            max_cpu_workers=1,
            max_llm_parallel=1,
            max_total_tasks=2,
            resource_check_interval=0.01,
        ),
        resource_manager=AlwaysAvailable(),
    )


def run_args(tmp_path, *extra):
    snapshot_path = save_json_snapshot(make_snapshot(), tmp_path / "aapl.json")
    return build_parser().parse_args(
        [
            "--snapshot",
            str(snapshot_path),
            "--report",
            str(tmp_path / "report.json"),
            "--sma-fast-period",
            "10",
            "--sma-slow-period",
            "20",
            *extra,
        ]
    )


def test_cli_passes_timeout_to_cpu_task(tmp_path):
    created = []

    def factory():
        orchestrator = make_orchestrator()
        created.append(orchestrator)
        return orchestrator

    asyncio.run(
        run_backtest(run_args(tmp_path, "--timeout", "42"), orchestrator_factory=factory)
    )

    (task,) = created[0].scheduler._tasks.values()
    assert task.metadata["timeout_seconds"] == 42.0
    assert task.metadata["requested_by"] == "backtesting-cli"


def test_cli_timeout_terminates_running_backtest(tmp_path):
    started = time.monotonic()

    with pytest.raises(BacktestTaskError, match="TaskTimeoutError"):
        asyncio.run(
            run_backtest(
                run_args(tmp_path, "--timeout", "0.5"),
                orchestrator_factory=make_slow_orchestrator,
            )
        )

    # Without a CPU task timeout, shutdown would wait for the 30 s sleep.
    assert time.monotonic() - started < 5
    assert not (tmp_path / "report.json").exists()


class FakeProvider:
    def __init__(self, bars):
        self.bars = bars
        self.calls = []

    def fetch(self, ticker, period="1y", interval="1d", start=None, end=None):
        self.calls.append(
            {
                "ticker": ticker,
                "period": period,
                "interval": interval,
                "start": start,
                "end": end,
            }
        )
        return list(self.bars)


CAPTURED_AT = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)


def capture_args(out, *extra):
    return build_capture_parser().parse_args(
        ["--ticker", " aapl ", "--out", str(out), *extra]
    )


@pytest.mark.parametrize("name", ["aapl-1d.json", "aapl-1d.csv"])
def test_capture_writes_verified_snapshot(tmp_path, name):
    provider = FakeProvider(make_snapshot().bars)
    out = tmp_path / "data" / name

    path = capture_snapshot(
        capture_args(out, "--start", "2025-01-01", "--end", "2025-03-01"),
        provider_factory=lambda: provider,
        now=lambda: CAPTURED_AT,
    )

    loader = load_json_snapshot if name.endswith(".json") else load_csv_snapshot
    snapshot = loader(path)
    assert path == out
    assert snapshot.bars == make_snapshot().bars
    assert snapshot.metadata == HistoricalDataMetadata(
        ticker="AAPL",
        interval="1d",
        source="yahoo_finance",
        captured_at=CAPTURED_AT,
        prices_adjusted=True,
    )
    assert provider.calls == [
        {
            "ticker": "AAPL",
            "period": "1y",
            "interval": "1d",
            "start": "2025-01-01",
            "end": "2025-03-01",
        }
    ]


def test_captured_snapshot_runs_through_backtest_cli(tmp_path):
    out = capture_snapshot(
        capture_args(tmp_path / "aapl.json"),
        provider_factory=lambda: FakeProvider(make_snapshot().bars),
        now=lambda: CAPTURED_AT,
    )
    args = build_parser().parse_args(
        [
            "--snapshot",
            str(out),
            "--report",
            str(tmp_path / "report.json"),
            "--sma-fast-period",
            "10",
            "--sma-slow-period",
            "20",
        ]
    )

    report = load_backtest_report(
        asyncio.run(run_backtest(args, orchestrator_factory=make_orchestrator))
    )
    assert report["snapshot"]["source"] == "yahoo_finance"
    assert report["snapshot"]["captured_at"] == CAPTURED_AT.isoformat()


def test_capture_refuses_to_overwrite_without_flag(tmp_path):
    out = tmp_path / "aapl.json"
    out.write_text("{}")
    provider = FakeProvider(make_snapshot().bars)

    with pytest.raises(ValueError, match="--overwrite"):
        capture_snapshot(capture_args(out), provider_factory=lambda: provider)
    assert provider.calls == []
    assert out.read_text() == "{}"

    capture_snapshot(
        capture_args(out, "--overwrite"),
        provider_factory=lambda: provider,
        now=lambda: CAPTURED_AT,
    )
    assert json.loads(out.read_text())["metadata"]["ticker"] == "AAPL"


def test_capture_rejects_unsupported_extension_before_download(tmp_path):
    provider = FakeProvider(make_snapshot().bars)
    with pytest.raises(ValueError, match=".json or .csv"):
        capture_snapshot(
            capture_args(tmp_path / "aapl.txt"),
            provider_factory=lambda: provider,
        )
    assert provider.calls == []


def test_capture_rejects_empty_provider_result(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        capture_snapshot(
            capture_args(tmp_path / "aapl.json"),
            provider_factory=lambda: FakeProvider([]),
        )
    assert not (tmp_path / "aapl.json").exists()


def test_main_dispatches_capture_subcommand(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_capture(args):
        calls.append(args)
        return args.out

    monkeypatch.setattr("backtesting.cli.capture_snapshot", fake_capture)
    out = tmp_path / "aapl.json"

    assert main(["capture", "--ticker", "AAPL", "--out", str(out)]) == 0
    assert calls[0].ticker == "AAPL"
    assert calls[0].interval == "1d"
    assert "Snapshot captured" in capsys.readouterr().out


def test_main_without_subcommand_keeps_backtest_interface(tmp_path, monkeypatch):
    seen = []

    async def fake_run(args):
        seen.append(args)
        return args.report

    monkeypatch.setattr("backtesting.cli.run_backtest", fake_run)

    assert main(["--snapshot", "a.json", "--report", str(tmp_path / "r.json")]) == 0
    assert seen[0].snapshot.name == "a.json"


def test_capture_records_repairs_in_the_snapshot_source(tmp_path):
    from backtesting.snapshots import load_json_snapshot

    class RepairingProvider(FakeProvider):
        def fetch(self, ticker, period="1y", interval="1d", start=None, end=None, repair=False):
            self.repair = repair
            self.last_repairs = {"dropped": 3, "clamped": 1} if repair else {"dropped": 0, "clamped": 0}
            return list(self.bars)

    provider = RepairingProvider(make_snapshot().bars)
    args = capture_args(tmp_path / "r.json", "--repair-ohlc")

    path = capture_snapshot(args, provider_factory=lambda: provider)

    assert provider.repair is True
    assert load_json_snapshot(path).metadata.source == (
        "yahoo_finance (repaired: 3 bars dropped, 1 high/low clamped)"
    )
    plain = capture_args(tmp_path / "p.json")
    path = capture_snapshot(plain, provider_factory=lambda: FakeProvider(make_snapshot().bars))
    assert load_json_snapshot(path).metadata.source == "yahoo_finance"
